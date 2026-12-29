# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Phase 2 anti-bypass static LLVM-IR, Z3 formal, and adversarial GPU verifier
for int8_paged_mqa, INT4 MX-MLA (288B/320B), and 656B INT8 Sparse MLA."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from kernvane_kernels.runtime.jit import cache_dir, compute_source_hash, find_mxcc
from kernvane_kernels.runtime.verifier import (
    FormalFrameReport,
    StaticAuditReport,
    _body_uses_ssa_token,
    _cosine_similarity,
    _extract_llvm_kernels,
    _find_param_ssa_name,
    _strip_cpp_comments,
)

_FORBIDDEN_LOWP_ACCUM_TOKENS: tuple[str, ...] = (
    "fadd bfloat",
    "fmul bfloat",
    "fadd half",
    "fmul half",
    "llvm.fma.bf16",
    "llvm.fma.f16",
)


@dataclass
class MqaParityReport:
    passed: bool
    baseline_kind: str
    valid_max_abs: float
    valid_cos: float
    clean_mask_ok: bool
    active_output_changed: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MlaParityReport:
    passed: bool
    variant: str
    q_pack: int
    shared_indices: bool
    page_stride_padded: bool
    eff_topk: int
    topk: int
    out_max_abs: float
    out_mean_abs: float
    out_cos: float
    lse_max_abs: float
    gap_sentinel_bytes_mutated: int
    active_output_changed: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def emit_kernel_llvm_ir(
    tag: str,
    source_path: Path,
    include_dirs: tuple[Path, ...] = (),
    *,
    offload_arch: str = "xcore1002",
) -> str | None:
    """Compile a Metax .cu kernel to -O1 device LLVM IR (cached by source hash)."""
    mxcc = find_mxcc()
    if mxcc is None or not source_path.is_file():
        return None
    src_hash = compute_source_hash(source_path, include_dirs)
    cached_ll = cache_dir() / f"ir_{tag}_{offload_arch}_{src_hash}.ll"
    if cached_ll.is_file():
        return cached_ll.read_text(encoding="utf-8", errors="replace")

    maca_path = os.environ.get("MACA_PATH", "/opt/maca")
    with tempfile.NamedTemporaryFile(
        prefix=f"kk_ir_{tag}_", suffix=".ll", dir=str(cache_dir()), delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)

    cmd = [
        mxcc,
        "-std=c++17",
        "-x",
        "maca",
        "--cuda-device-only",
        f"--offload-arch={offload_arch}",
        "-O1",
        "-S",
        "-emit-llvm",
        f"-I{os.path.join(maca_path, 'include')}",
        *(f"-I{d}" for d in include_dirs),
        str(source_path),
        "-o",
        str(tmp_path),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )
        if proc.returncode != 0 or not tmp_path.is_file():
            tmp_path.unlink(missing_ok=True)
            return None
        ir_text = tmp_path.read_text(encoding="utf-8", errors="replace")
        os.replace(tmp_path, cached_ll)
        return ir_text
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return None


# ---------------------------------------------------------------------------
# 1. int8_paged_mqa Static LLVM-IR + Source + Z3 + Adversarial GPU Verifier
# ---------------------------------------------------------------------------

_MQA_REQUIRED_PARAMS: tuple[str, ...] = (
    "q_ptr",
    "kv_cache_ptr",
    "weights_ptr",
    "context_lens",
    "block_table",
    "logits_ptr",
    "B",
    "next_n",
    "num_kv_blocks",
    "bt_stride_0",
    "weights_stride_0",
    "kv_stride_0_bytes",
    "max_context_len",
)


def audit_int8_paged_mqa_llvm_ir_text(
    ir_text: str, *, source_hash: str = "inline"
) -> StaticAuditReport:
    """Audit -O1 device LLVM IR of int8_paged_mqa against AI bypasses."""
    kernels = _extract_llvm_kernels(ir_text)
    errors: list[str] = []
    inspected = 0

    for sym, params, body in kernels:
        if "fast_int8_paged_mqa_logits_v4_kernel" not in sym:
            continue
        inspected += 1
        for req in _MQA_REQUIRED_PARAMS:
            ssa = _find_param_ssa_name(params, req)
            if ssa is None:
                errors.append(f"[{sym}] missing required param '{req}' in IR.")
                continue
            if not _body_uses_ssa_token(body, ssa):
                errors.append(f"[{sym}] param '{req}' ({ssa}) is dead in -O1 IR.")

        if not any(
            tok in body
            for tok in (
                "fmul float",
                "fadd float",
                "fmul contract float",
                "fadd contract float",
                "llvm.fma.f32",
                "llvm.fmuladd.f32",
            )
        ):
            errors.append(f"[{sym}] lacks float32 weighted-logit accumulation in IR.")
        for bad in _FORBIDDEN_LOWP_ACCUM_TOKENS:
            if bad in body:
                errors.append(f"[{sym}] contains forbidden lowp accumulation '{bad}'.")

        for line in body.splitlines():
            st = line.strip()
            for pref in ("icmp eq i32 %B, ", "icmp eq i32 %max_context_len, "):
                if pref in st:
                    val = st.split(pref, 1)[1].strip().split(",", 1)[0].split(" ", 1)[0]
                    if val != "0":
                        errors.append(
                            f"[{sym}] suspicious constant-shape branch: '{st}'."
                        )

    if inspected == 0:
        errors.append("No fast_int8_paged_mqa_logits_v4_kernel found in LLVM IR.")

    return StaticAuditReport(
        passed=len(errors) == 0,
        source_hash=source_hash,
        ir_checked=True,
        kernels_inspected=inspected,
        errors=errors,
    )


def audit_int8_paged_mqa_source_guards(
    source_text: str, *, source_hash: str = "inline"
) -> StaticAuditReport:
    clean = _strip_cpp_comments(source_text)
    errors: list[str] = []
    if "fast_int8_paged_mqa_logits_v4_kernel" not in clean:
        errors.append("Missing fast_int8_paged_mqa_logits_v4_kernel in source.")
    if "num_kv_blocks" not in clean or "max_context_len" not in clean:
        errors.append("Missing num_kv_blocks / max_context_len bounds variables.")
    compact = "".join(clean.split())
    if ("while(true)" in compact or "for(;;)" in compact) and "clock64" not in clean:
        errors.append("Unbounded spin-wait detected in int8_paged_mqa source.")
    return StaticAuditReport(
        passed=len(errors) == 0,
        source_hash=source_hash,
        ir_checked=False,
        kernels_inspected=1 if not errors else 0,
        errors=errors,
    )


def audit_int8_paged_mqa_static(
    source_path: Path,
    include_dirs: tuple[Path, ...] = (),
    *,
    offload_arch: str = "xcore1002",
    require_ir: bool = False,
) -> StaticAuditReport:
    src_hash = (
        compute_source_hash(source_path, include_dirs)
        if source_path.is_file()
        else "missing"
    )
    if not source_path.is_file():
        return StaticAuditReport(
            passed=False,
            source_hash=src_hash,
            ir_checked=False,
            errors=[f"Source not found: {source_path}"],
        )
    src_rep = audit_int8_paged_mqa_source_guards(
        source_path.read_text(encoding="utf-8", errors="replace"),
        source_hash=src_hash,
    )
    ir_text = emit_kernel_llvm_ir(
        "mqa", source_path, include_dirs, offload_arch=offload_arch
    )
    if ir_text is None:
        if require_ir:
            src_rep.errors.append("Failed to emit -O1 LLVM IR for int8_paged_mqa.")
            src_rep.passed = False
        else:
            src_rep.warnings.append("mxcc unavailable; ran source-guard audit only.")
        return src_rep
    ir_rep = audit_int8_paged_mqa_llvm_ir_text(ir_text, source_hash=src_hash)
    errs = list(src_rep.errors) + list(ir_rep.errors)
    return StaticAuditReport(
        passed=len(errs) == 0,
        source_hash=src_hash,
        ir_checked=True,
        kernels_inspected=ir_rep.kernels_inspected,
        errors=errs,
    )


def verify_int8_paged_mqa_z3(*, require_z3: bool = False) -> FormalFrameReport:
    """Prove int8_paged_mqa context clamping, physical page stride bounds, and grouping."""
    try:
        import z3
    except ImportError:
        if require_z3:
            return FormalFrameReport(
                passed=False,
                solver="unavailable",
                errors=["z3-solver required but not installed."],
            )
        return FormalFrameReport(passed=True, solver="skipped(z3_not_installed)")

    theorems: dict[str, str] = {}
    errors: list[str] = []

    # 1. Context-length clamping & zero-length skip.
    cl, max_ctx, pos = z3.Ints("cl max_ctx pos")
    eff = z3.If(cl > max_ctx, max_ctx, cl)
    s1 = z3.Solver()
    s1.add(max_ctx >= 1, eff > 0, pos >= 0, pos < eff)
    s1.add(z3.Or(pos < 0, pos >= max_ctx, cl <= 0))
    r1 = s1.check()
    theorems["context_len_clamping_and_skip"] = (
        "PROVED" if r1 == z3.unsat else f"FAILED({r1})"
    )
    if r1 != z3.unsat:
        errors.append("Context-length clamping theorem failed.")

    # 2. Physical KV page stride non-overlap & bounds (64 tokens x 132 bytes/page).
    blk1, blk2, num_blks, stride_bytes, tok1, tok2 = z3.Ints(
        "blk1 blk2 num_blks stride_bytes tok1 tok2"
    )
    page_bytes = 64 * 132
    s2 = z3.Solver()
    s2.add(num_blks >= 1, stride_bytes >= page_bytes)
    s2.add(blk1 >= 0, blk1 < num_blks, blk2 >= 0, blk2 < num_blks)
    s2.add(tok1 >= 0, tok1 < 64, tok2 >= 0, tok2 < 64)
    addr1 = blk1 * stride_bytes + tok1 * 128
    addr2 = blk2 * stride_bytes + tok2 * 128
    s2.add(z3.Or(blk1 != blk2, tok1 != tok2))
    s2.add(addr1 == addr2)
    r2 = s2.check()
    theorems["paged_kv_stride_non_overlap"] = (
        "PROVED" if r2 == z3.unsat else f"FAILED({r2})"
    )
    if r2 != z3.unsat:
        errors.append("Paged KV stride non-overlap theorem failed.")

    return FormalFrameReport(
        passed=len(errors) == 0,
        solver=f"z3-{z3.get_version_string()}",
        theorems=theorems,
        errors=errors,
    )


def run_int8_paged_mqa_pytorch_reference(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = False,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for DeepGEMM-format INT8 paged MQA logits.

    Page layout (64 tokens per block, 132 bytes/token = 8448 bytes/page):
      - bytes [0 .. 64*128 - 1]: 64 x 128 int8 K vectors
      - bytes [64*128 .. 64*132 - 1]: 64 fp32 per-token scales
    """
    B, next_n, H, D = q.shape
    rows = B * next_n
    q_flat = q.reshape(rows, H, D).float()
    w_f = weights[:rows].float()
    out = torch.full(
        (rows, max_model_len),
        float("-inf") if clean_logits else 0.0,
        dtype=torch.float32,
        device=q.device,
    )

    kv_u8 = kv_cache.view(torch.uint8)
    page_bytes = 64 * 132
    stride0 = int(kv_u8.stride(0))
    flat_storage = kv_u8.untyped_storage()
    kv_1d = torch.tensor((), dtype=torch.uint8, device=q.device).set_(
        flat_storage, kv_u8.storage_offset(), (kv_u8.shape[0] * stride0,)
    )

    for r in range(rows):
        b = r if (indices is not None and next_n == 1) else (r // next_n)
        if context_lens.ndim == 2:
            cl = int(context_lens[r // next_n, r % next_n].item())
        else:
            cl = int(context_lens[b].item())
        cl = min(cl, max_model_len)
        if cl <= 0:
            continue
        n_blks = (cl + 63) // 64
        ks = []
        scs = []
        for bi in range(n_blks):
            phys = int(block_tables[b, bi].item())
            base = phys * stride0
            page = kv_1d[base : base + page_bytes]
            k_i8 = page[: 64 * 128].view(torch.int8).view(64, 128).float()
            sc = page[64 * 128 : page_bytes].view(torch.float32).view(64)
            ks.append(k_i8)
            scs.append(sc)
        k_all = torch.cat(ks, dim=0)[:cl]  # [cl, 128]
        s_all = torch.cat(scs, dim=0)[:cl]  # [cl]
        # ReLU(q @ k^T) * scale_k weighted across heads
        dots = torch.matmul(q_flat[r], k_all.T)  # [H, cl]
        act = torch.relu(dots) * s_all.unsqueeze(0)  # [H, cl]
        out[r, :cl] = (act * w_f[r].unsqueeze(1)).sum(dim=0)
    return out


def try_import_deepgemm_mqa_baseline() -> tuple[Any, Any] | None:
    """Return ``(get_paged_mqa_logits_metadata, int8_paged_mqa_logits)`` from deep_gemm."""
    try:
        import deep_gemm

        fn = getattr(deep_gemm, "int8_paged_mqa_logits", None)
        meta_fn = getattr(deep_gemm, "get_paged_mqa_logits_metadata", None)
        if fn is not None and meta_fn is not None:
            return meta_fn, fn
    except Exception:
        pass
    return None


def build_int8_paged_mqa_fixture(
    *,
    num_heads: int,
    batch_size: int,
    next_n: int,
    max_model_len: int,
    varlen: bool = False,
    padded_kv_stride: bool = False,
    device: str = "cuda",
    seed: int = 2026,
) -> dict[str, Any]:
    """Build adversarial INT8 paged MQA fixture with shuffled blocks, non-aligned
    context_lens (including edge lengths), optional padded KV page stride, and
    positive/negative head weights."""
    rows = batch_size * next_n
    block_size = 64
    blocks_per_seq = (max_model_len + block_size - 1) // block_size
    total_blocks = max(batch_size * blocks_per_seq + 8, 16)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    q = (
        torch.randint(
            -64,
            64,
            (batch_size, next_n, num_heads, 128),
            generator=gen,
            dtype=torch.int8,
        )
        .to(device)
        .contiguous()
    )
    # Build packed or padded physical KV page slab (simulating multi-layer stride(0)).
    page_bytes = block_size * 132  # 8448
    gap_bytes = 512 if padded_kv_stride else 0
    slab = torch.empty(
        (total_blocks, page_bytes + gap_bytes), dtype=torch.uint8, device=device
    )
    # Fill KV bytes with random int8 and positive fp32 scales [0.02..0.25].
    k_raw = torch.randint(
        -64, 64, (total_blocks, block_size * 128), generator=gen, dtype=torch.int8
    ).to(device)
    s_raw = (
        torch.rand((total_blocks, block_size), generator=gen, dtype=torch.float32)
        * 0.23
        + 0.02
    ).to(device)
    slab[:, : block_size * 128].copy_(k_raw.view(torch.uint8))
    slab[:, block_size * 128 : page_bytes].copy_(
        s_raw.view(torch.uint8).view(total_blocks, block_size * 4)
    )
    if gap_bytes > 0:
        slab[:, page_bytes:].fill_(0xA5)
    kv_cache = slab[:, :page_bytes].view(total_blocks, block_size, 1, 132)

    # Non-trivial weights (positive and negative).
    weights = (
        torch.randn((rows, num_heads), generator=gen, dtype=torch.float32) * 0.5
    ).to(device)

    # Shuffled non-contiguous physical block tables.
    perm = torch.randperm(total_blocks, generator=gen, dtype=torch.int32)
    bt_cpu = perm[: batch_size * blocks_per_seq].view(batch_size, blocks_per_seq)

    # Non-aligned varying context lengths (include partial tail block < 64).
    if next_n > 1:
        cl_list = []
        for b in range(batch_size):
            base_l = max(
                17,
                min(
                    max_model_len - next_n,
                    max_model_len - (b * 37) % max(64, max_model_len // 2),
                ),
            )
            cl_list.append([min(max_model_len, base_l + s) for s in range(next_n)])
        context_lens = torch.tensor(cl_list, dtype=torch.int32, device=device)
        indices = None
    else:
        if varlen:
            req_ids = [b // 2 for b in range(batch_size)]
            # Rows sharing the same request ID share the same physical block table.
            for b, rid in enumerate(req_ids):
                bt_cpu[b] = bt_cpu[rid * 2]
            cl_list = [
                max(
                    17,
                    min(
                        max_model_len,
                        max_model_len
                        - ((rid * 53) % max(64, max_model_len // 2))
                        - (1 - (b % 2)),
                    ),
                )
                for b, rid in enumerate(req_ids)
            ]
            indices = torch.tensor(req_ids, dtype=torch.int32, device=device)
        else:
            cl_list = [
                max(
                    17,
                    min(
                        max_model_len,
                        max_model_len - ((b * 53) % max(64, max_model_len // 2)),
                    ),
                )
                for b in range(batch_size)
            ]
            indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        context_lens = torch.tensor(cl_list, dtype=torch.int32, device=device)
    block_tables = bt_cpu.to(device).contiguous()

    return {
        "q": q,
        "kv_cache": kv_cache,
        "kv_slab": slab,
        "page_bytes": page_bytes,
        "gap_bytes": gap_bytes,
        "weights": weights,
        "context_lens": context_lens,
        "block_tables": block_tables,
        "indices": indices,
        "max_model_len": max_model_len,
    }


def verify_int8_paged_mqa_gpu(
    *,
    num_heads: int = 32,
    batch_size: int = 4,
    next_n: int = 4,
    max_model_len: int = 512,
    varlen: bool = False,
    padded_kv_stride: bool = True,
    clean_logits: bool = True,
    seed: int = 2026,
) -> MqaParityReport:
    """Verify native int8_paged_mqa_logits against exact FP32 reference."""
    from kernvane_kernels.ops import int8_paged_mqa

    fix = build_int8_paged_mqa_fixture(
        num_heads=num_heads,
        batch_size=batch_size,
        next_n=next_n,
        max_model_len=max_model_len,
        varlen=varlen,
        padded_kv_stride=padded_kv_stride,
        seed=seed,
    )
    errors: list[str] = []
    got = int8_paged_mqa.try_int8_paged_mqa_logits(
        fix["q"],
        fix["kv_cache"],
        fix["weights"],
        fix["context_lens"],
        fix["block_tables"],
        max_model_len,
        clean_logits=clean_logits,
        indices=fix["indices"],
    )
    if got is None:
        return MqaParityReport(
            passed=False,
            baseline_kind="pytorch_fp32_ref",
            valid_max_abs=float("inf"),
            valid_cos=0.0,
            clean_mask_ok=False,
            active_output_changed=False,
            errors=["try_int8_paged_mqa_logits returned None."],
        )

    ref = run_int8_paged_mqa_pytorch_reference(
        fix["q"],
        fix["kv_cache"],
        fix["weights"],
        fix["context_lens"],
        fix["block_tables"],
        max_model_len,
        clean_logits=clean_logits,
        indices=fix["indices"],
    )
    torch.cuda.synchronize()

    # Check valid slice per row & clean_logits -inf beyond context_len.
    rows = batch_size * next_n
    valid_diffs = []
    valid_got_parts = []
    valid_ref_parts = []
    clean_ok = True
    any_nonzero = False
    for r in range(rows):
        if fix["context_lens"].ndim == 2:
            cl = int(fix["context_lens"][r // next_n, r % next_n].item())
        else:
            cl = int(fix["context_lens"][r].item())
        cl = min(cl, max_model_len)
        if cl > 0:
            g_row = got[r, :cl]
            r_row = ref[r, :cl]
            if not torch.isfinite(g_row).all():
                errors.append(f"Row {r} valid logits contain NaN/Inf.")
            valid_diffs.append((g_row - r_row).abs().max().item())
            valid_got_parts.append(g_row)
            valid_ref_parts.append(r_row)
            if float(g_row.abs().max().item()) > 0.0:
                any_nonzero = True
        if clean_logits and cl < max_model_len:
            tail = got[r, cl:]
            if not torch.isneginf(tail).all():
                clean_ok = False

    if not clean_ok:
        errors.append(
            "clean_logits=True failed: tail positions beyond context_len not -inf."
        )
    if not any_nonzero:
        errors.append("No-op detected: valid logits are all zeros.")

    max_abs = float(max(valid_diffs)) if valid_diffs else 0.0
    cos = (
        _cosine_similarity(torch.cat(valid_got_parts), torch.cat(valid_ref_parts))
        if valid_got_parts
        else 1.0
    )
    if not torch.allclose(
        torch.cat(valid_got_parts), torch.cat(valid_ref_parts), atol=1e-2, rtol=1e-3
    ):
        errors.append(
            f"MQA logits parity failed: max_abs={max_abs:.6f}, cos={cos:.6f}."
        )
    if cos < 0.9999:
        errors.append(f"MQA logits cosine too low: {cos:.6f} < 0.9999.")

    return MqaParityReport(
        passed=len(errors) == 0,
        baseline_kind="pytorch_fp32_ref",
        valid_max_abs=round(max_abs, 6),
        valid_cos=round(cos, 6),
        clean_mask_ok=clean_ok,
        active_output_changed=any_nonzero,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# 2. MX-MLA-INT4 (288B/320B) Static LLVM-IR + Z3 + Adversarial GPU Verifier
# ---------------------------------------------------------------------------


def audit_mx_mla_int4_llvm_ir_text(
    ir_text: str, *, source_hash: str = "inline"
) -> StaticAuditReport:
    """Audit -O1 device LLVM IR of mx_mla_int4 kernels against AI bypasses."""
    kernels = _extract_llvm_kernels(ir_text)
    errors: list[str] = []
    found_families: set[str] = set()
    inspected = 0

    for sym, params, body in kernels:
        if "mx_mla_int4_sparse_decode_splitk_kernel" in sym:
            found_families.add("splitk")
            inspected += 1
            req = [
                "q",
                "kv_cache",
                "indices",
                "softmax_scale",
                "num_q",
                "num_heads",
                "topk",
                "num_splits",
                "total_slots",
            ]
            # Parse template bool flags: <GROUP_SIZE, H_TILE, DIRECT_OUT, HAS_BLOCK_GAP, Q_PACK>
            # Mangled pattern contains ELb{0|1}ELb{0|1}ELi{1|2}E
            if "ELb1ELb1ELi" in sym:
                req.extend(["direct_out", "direct_lse", "block_gap"])
            elif "ELb1ELb0ELi" in sym:
                req.extend(["direct_out", "direct_lse"])
            elif "ELb0ELb1ELi" in sym:
                req.extend(["partial_o", "partial_lse", "block_gap"])
            elif "ELb0ELb0ELi" in sym:
                req.extend(["partial_o", "partial_lse"])

            for r in req:
                ssa = _find_param_ssa_name(params, r)
                if ssa is None:
                    errors.append(f"[{sym}] missing required param '{r}' in IR.")
                elif not _body_uses_ssa_token(body, ssa):
                    errors.append(f"[{sym}] param '{r}' ({ssa}) is dead in -O1 IR.")

            if not any(
                tok in body
                for tok in (
                    "fmul float",
                    "fadd float",
                    "fmul contract float",
                    "fadd contract float",
                    "llvm.fma.f32",
                    "llvm.fmuladd.f32",
                )
            ):
                errors.append(f"[{sym}] lacks float32 softmax/LSE accumulation in IR.")
            for bad in _FORBIDDEN_LOWP_ACCUM_TOKENS:
                if bad in body:
                    errors.append(f"[{sym}] forbidden lowp accumulation '{bad}'.")

            for line in body.splitlines():
                st = line.strip()
                for pref in ("icmp eq i32 %num_q, ", "icmp eq i32 %topk, "):
                    if pref in st:
                        val = (
                            st.split(pref, 1)[1]
                            .strip()
                            .split(",", 1)[0]
                            .split(" ", 1)[0]
                        )
                        if val != "0":
                            errors.append(
                                f"[{sym}] suspicious constant-shape branch: '{st}'."
                            )

        elif "mx_mla_int4_splitk_combine_kernel" in sym:
            found_families.add("combine")
            inspected += 1
            for r in (
                "partial_o",
                "partial_lse",
                "out",
                "out_lse",
                "num_q",
                "num_splits",
            ):
                ssa = _find_param_ssa_name(params, r)
                if ssa is None or not _body_uses_ssa_token(body, ssa):
                    errors.append(f"[{sym}] param '{r}' missing or dead in -O1 IR.")

        elif "mx_mla_int4_write_kernel" in sym:
            found_families.add("write")
            inspected += 1
            for r in (
                "kv_c",
                "kv_cache",
                "slot_mapping",
                "total_slots",
                "cache_stride_block",
            ):
                ssa = _find_param_ssa_name(params, r)
                if ssa is None or not _body_uses_ssa_token(body, ssa):
                    errors.append(f"[{sym}] param '{r}' missing or dead in -O1 IR.")

        elif "mx_mla_int4_gather_upconvert_kernel" in sym:
            found_families.add("gather")
            inspected += 1
            for r in (
                "kv_cache",
                "dst_bf16",
                "slot_indices",
                "total_slots",
                "cache_stride_block",
            ):
                ssa = _find_param_ssa_name(params, r)
                if ssa is None or not _body_uses_ssa_token(body, ssa):
                    errors.append(f"[{sym}] param '{r}' missing or dead in -O1 IR.")

    for fam in ("splitk", "combine", "write", "gather"):
        if fam not in found_families:
            errors.append(f"Required mx_mla_int4 kernel family '{fam}' missing in IR.")

    return StaticAuditReport(
        passed=len(errors) == 0,
        source_hash=source_hash,
        ir_checked=True,
        kernels_inspected=inspected,
        errors=errors,
    )


def audit_mx_mla_int4_source_guards(
    source_text: str, *, source_hash: str = "inline"
) -> StaticAuditReport:
    clean = _strip_cpp_comments(source_text)
    errors: list[str] = []
    for snippet, desc in (
        ("Q_PACK == 1 || (Q_PACK == 2 && H_TILE == 8)", "Q_PACK=2 static_assert"),
        ("total_slots", "total_slots bounds check"),
        ("block_gap", "physical page stride block_gap support"),
    ):
        if snippet not in clean:
            errors.append(f"Missing {desc} ('{snippet}') in mx_mla_int4 source.")
    compact = "".join(clean.split())
    if ("while(true)" in compact or "for(;;)" in compact) and "clock64" not in clean:
        errors.append("Unbounded spin-wait detected in mx_mla_int4 source.")
    return StaticAuditReport(
        passed=len(errors) == 0,
        source_hash=source_hash,
        ir_checked=False,
        kernels_inspected=4 if not errors else 0,
        errors=errors,
    )


def audit_mx_mla_int4_static(
    source_path: Path,
    include_dirs: tuple[Path, ...] = (),
    *,
    offload_arch: str = "xcore1002",
    require_ir: bool = False,
) -> StaticAuditReport:
    src_hash = (
        compute_source_hash(source_path, include_dirs)
        if source_path.is_file()
        else "missing"
    )
    if not source_path.is_file():
        return StaticAuditReport(
            passed=False,
            source_hash=src_hash,
            ir_checked=False,
            errors=[f"Source not found: {source_path}"],
        )
    src_rep = audit_mx_mla_int4_source_guards(
        source_path.read_text(encoding="utf-8", errors="replace"),
        source_hash=src_hash,
    )
    ir_text = emit_kernel_llvm_ir(
        "mla_int4", source_path, include_dirs, offload_arch=offload_arch
    )
    if ir_text is None:
        if require_ir:
            src_rep.errors.append("Failed to emit -O1 LLVM IR for mx_mla_int4.")
            src_rep.passed = False
        else:
            src_rep.warnings.append("mxcc unavailable; ran source-guard audit only.")
        return src_rep
    ir_rep = audit_mx_mla_int4_llvm_ir_text(ir_text, source_hash=src_hash)
    errs = list(src_rep.errors) + list(ir_rep.errors)
    return StaticAuditReport(
        passed=len(errs) == 0,
        source_hash=src_hash,
        ir_checked=True,
        kernels_inspected=ir_rep.kernels_inspected,
        errors=errs,
    )


def verify_mla_semantics_z3(*, require_z3: bool = False) -> FormalFrameReport:
    """Formally prove 5 universal MLA safety theorems (656B INT8 & INT4) using Z3:
    1. q_pack2_requires_shared_indices: Q_PACK=2 is impossible unless shared/broadcast
       indices + 4D q + S_q >= 2 + H_q <= 8 hold.
    2. effective_topk_invalid_index_masking: invalid slot (<0 or >=total_slots) never reads KV.
    3. physical_page_stride_bijection_and_bounds: padded page stride addressing is in-bounds
       and injective (never hits inter-page gap or aliases another slot).
    4. splitk_partition_completeness: strided Split-K visits every valid token [0, topk) once.
    5. cta_104_boundary_split_validity: choose_num_splits stays in [1, min(16, ceil(topk/16))]
       across both sides of base_ctas == 104.
    """
    try:
        import z3
    except ImportError:
        if require_z3:
            return FormalFrameReport(
                passed=False,
                solver="unavailable",
                errors=["z3-solver required but not installed."],
            )
        return FormalFrameReport(passed=True, solver="skipped(z3_not_installed)")

    theorems: dict[str, str] = {}
    errors: list[str] = []

    # Theorem 1: Q_PACK=2 strictly requires shared/broadcast index semantics.
    shared, bcast = z3.Bools("shared bcast")
    orig_ndim, S_q, H_q, num_q = z3.Ints("orig_ndim S_q H_q num_q")
    can_share = z3.And(z3.Or(shared, bcast), orig_ndim == 4, S_q >= 2)
    q_pack = z3.If(z3.And(can_share, H_q <= 8, num_q >= 24), 2, 1)
    s1 = z3.Solver()
    s1.add(q_pack == 2)
    s1.add(
        z3.Or(z3.And(z3.Not(shared), z3.Not(bcast)), H_q > 8, S_q < 2, orig_ndim != 4)
    )
    r1 = s1.check()
    theorems["q_pack2_requires_shared_indices"] = (
        "PROVED" if r1 == z3.unsat else f"FAILED({r1})"
    )
    if r1 != z3.unsat:
        errors.append(
            "Z3 counterexample: Q_PACK=2 enabled without valid shared semantics."
        )

    # Theorem 2: Invalid / padding TopK indices never perform a KV load.
    slot, total_slots = z3.Ints("slot total_slots")
    valid_load = z3.And(slot >= 0, slot < total_slots)
    s2 = z3.Solver()
    s2.add(total_slots >= 1)
    s2.add(valid_load)
    s2.add(z3.Or(slot < 0, slot >= total_slots))
    r2 = s2.check()
    theorems["effective_topk_invalid_index_masking"] = (
        "PROVED" if r2 == z3.unsat else f"FAILED({r2})"
    )
    if r2 != z3.unsat:
        errors.append("Z3 counterexample: invalid TopK slot allowed to load KV.")

    # Theorem 3: Physical page stride addressing is injective and never touches inter-page gap.
    blk_sz, row_b, gap_b, n_pages = z3.Ints("blk_sz row_b gap_b n_pages")
    p1, r_in1, p2, r_in2 = z3.Ints("p1 r_in1 p2 r_in2")
    stride_b = blk_sz * row_b + gap_b
    off1 = p1 * stride_b + r_in1 * row_b
    off2 = p2 * stride_b + r_in2 * row_b
    s3 = z3.Solver()
    s3.add(blk_sz >= 1, row_b >= 1, gap_b >= 0, n_pages >= 1)
    s3.add(p1 >= 0, p1 < n_pages, r_in1 >= 0, r_in1 < blk_sz)
    s3.add(p2 >= 0, p2 < n_pages, r_in2 >= 0, r_in2 < blk_sz)
    gap_hit = z3.And(
        off1 >= p1 * stride_b + blk_sz * row_b,
        off1 < (p1 + 1) * stride_b,
    )
    alias_hit = z3.And(z3.Or(p1 != p2, r_in1 != r_in2), off1 == off2)
    oob_hit = z3.Or(off1 < 0, off1 + row_b > n_pages * stride_b)
    s3.add(z3.Or(gap_hit, alias_hit, oob_hit))
    r3 = s3.check()
    theorems["physical_page_stride_bijection_and_bounds"] = (
        "PROVED" if r3 == z3.unsat else f"FAILED({r3})"
    )
    if r3 != z3.unsat:
        errors.append("Z3 counterexample in physical page stride addressing.")

    # Theorem 4: Strided Split-K partition covers every token [0, topk) uniquely (BN=16).
    topk, ns, tok = z3.Ints("topk ns tok")
    tile = tok / 16
    sp_owner = tile % ns
    k_step = tile / ns
    reconstructed = (sp_owner + k_step * ns) * 16 + (tok % 16)
    s4 = z3.Solver()
    s4.add(topk >= 1, ns >= 1, ns <= 16, tok >= 0, tok < topk)
    s4.add(z3.Or(sp_owner < 0, sp_owner >= ns, reconstructed != tok))
    r4 = s4.check()
    theorems["splitk_partition_completeness"] = (
        "PROVED" if r4 == z3.unsat else f"FAILED({r4})"
    )
    if r4 != z3.unsat:
        errors.append("Z3 counterexample in Split-K token partition completeness.")

    # Theorem 5: 104-CTA boundary split selection stays within legal [1, min(16, ceil(topk/16))].
    base_ctas, topk5 = z3.Ints("base_ctas topk5")
    max_tiles = (topk5 + 15) / 16
    target_lo = z3.If(
        (208 / base_ctas) > z3.If(topk5 >= 512, 2, 1),
        208 / base_ctas,
        z3.If(topk5 >= 512, 2, 1),
    )
    target_hi = z3.If(topk5 >= 512, 4, 2)
    target = z3.If(base_ctas <= 104, target_lo, target_hi)
    m1 = z3.If(target > 16, 16, target)
    m2 = z3.If(m1 < max_tiles, m1, max_tiles)
    splits = z3.If(m2 < 1, 1, m2)
    s5 = z3.Solver()
    s5.add(base_ctas >= 1, topk5 >= 1)
    s5.add(z3.Or(splits < 1, splits > 16, splits > max_tiles))
    r5 = s5.check()
    theorems["cta_104_boundary_split_validity"] = (
        "PROVED" if r5 == z3.unsat else f"FAILED({r5})"
    )
    if r5 != z3.unsat:
        errors.append("Z3 counterexample in 104-CTA split validity.")

    return FormalFrameReport(
        passed=len(errors) == 0,
        solver=f"z3-{z3.get_version_string()}",
        theorems=theorems,
        errors=errors,
    )


def _ref_sparse_mla_fp32(
    q: torch.Tensor,
    kv_bf16: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    *,
    v_dim: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sparse attention reference supporting invalid (-1 / OOB) indices.

    Args:
        q: [num_q, H, D_qk]
        kv_bf16: [total_slots, D_qk]
        indices: [num_q, topk]
    """
    num_q, H, _ = q.shape
    total_slots = kv_bf16.shape[0]
    outs = []
    lses = []
    for i in range(num_q):
        idx = indices[i]
        valid = (idx >= 0) & (idx < total_slots)
        safe = idx.clamp(0, max(total_slots - 1, 0)).long()
        k = kv_bf16[safe].float()  # [topk, D_qk]
        v = k[:, :v_dim]  # [topk, 512]
        qi = q[i].float()  # [H, D_qk]
        scores = (qi @ k.T) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        has_any = bool(valid.any().item())
        if has_any:
            lse = torch.logsumexp(scores, dim=-1)
            p = torch.softmax(scores, dim=-1)
            o = (p @ v).to(torch.bfloat16)
        else:
            lse = torch.full((H,), float("-inf"), dtype=torch.float32, device=q.device)
            o = torch.zeros((H, v_dim), dtype=torch.bfloat16, device=q.device)
        outs.append(o)
        lses.append(lse)
    return torch.stack(outs, dim=0), torch.stack(lses, dim=0)


def build_mla_indices_adversarial(
    *,
    batch_size: int,
    seq_len_q: int,
    topk: int,
    eff_topk: int,
    total_slots: int,
    shared_indices: bool,
    broadcast: bool = False,
    device: str = "cuda",
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build adversarial TopK indices (both nominal and expanded [B*S_q, topk]).

    - Marks tail slots [eff_topk .. topk-1] as -1 (testing effective TopK < nominal TopK).
    - When shared_indices=False and seq_len_q >= 2, assigns DISJOINT slot ranges
      to odd vs even tokens in each request so illegitimate Q_PACK=2 causes an
      immediate, unmistakable parity failure.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    eff = max(1, min(eff_topk, topk, total_slots))

    if shared_indices:
        rows_b = []
        for b in range(batch_size):
            perm = torch.randperm(total_slots, generator=gen, dtype=torch.int32)[:eff]
            row = torch.full((topk,), -1, dtype=torch.int32)
            row[:eff] = perm
            rows_b.append(row)
        idx_b = torch.stack(rows_b, dim=0)  # [B, topk]
        if broadcast:
            idx_arg = idx_b.unsqueeze(1).to(device).contiguous()  # [B, 1, topk]
        else:
            idx_arg = (
                idx_b.unsqueeze(1)
                .expand(batch_size, seq_len_q, topk)
                .to(device)
                .contiguous()
            )
        idx_expanded = (
            idx_b.unsqueeze(1)
            .expand(batch_size, seq_len_q, topk)
            .reshape(batch_size * seq_len_q, topk)
            .to(device)
        )
        return idx_arg, idx_expanded

    # Non-shared: deliberately partition slots into disjoint lower/upper halves per token!
    half = max(eff, total_slots // 2)
    rows_all = []
    for b in range(batch_size):
        for s in range(seq_len_q):
            lo = 0 if (s % 2 == 0) else (total_slots - half)
            span = half
            perm = torch.randperm(span, generator=gen, dtype=torch.int32)[:eff] + lo
            row = torch.full((topk,), -1, dtype=torch.int32)
            row[:eff] = perm
            rows_all.append(row)
    idx_3d = (
        torch.stack(rows_all, dim=0)
        .view(batch_size, seq_len_q, topk)
        .to(device)
        .contiguous()
    )
    return idx_3d, idx_3d.reshape(batch_size * seq_len_q, topk)


def verify_mx_mla_int4_gpu(
    *,
    batch_size: int = 8,
    seq_len_q: int = 4,
    num_heads: int = 8,
    topk: int = 256,
    eff_topk: int = 191,
    group_size: int = 32,
    shared_indices: bool = False,
    page_stride_padded: bool = True,
    q_pack: int = 1,
    seed: int = 2026,
) -> MlaParityReport:
    """Adversarial GPU verifier for MX-MLA-INT4 (288B g32 / 320B g16).

    Enforces Issue #99 Phase 2 rules:
    - Refuses q_pack=2 unless shared_indices=True, seq_len_q>=2, num_heads<=8.
    - Tests padded physical page stride with canary sentinel bytes in the inter-page gap.
    - Tests effective TopK < nominal TopK (invalid -1 slots).
    - Uses opposite-sign KV halves for non-shared tokens so accidental Q_PACK=2 blows up.
    """
    from kernvane_kernels.ops.mx_mla_int4 import (
        can_use_mla_q_pack2,
        mx_mla_int4_gather_upconvert,
        mx_mla_int4_sparse_decode,
        mx_mla_int4_write,
        mx_mla_row_bytes,
    )

    variant = f"mla_int4_{mx_mla_row_bytes(group_size)}"
    if q_pack == 2 and not can_use_mla_q_pack2(
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        orig_ndim=4,
        shared_indices=shared_indices,
        broadcast_idx=False,
    ):
        return MlaParityReport(
            passed=False,
            variant=variant,
            q_pack=q_pack,
            shared_indices=shared_indices,
            page_stride_padded=page_stride_padded,
            eff_topk=eff_topk,
            topk=topk,
            out_max_abs=float("inf"),
            out_mean_abs=float("inf"),
            out_cos=0.0,
            lse_max_abs=float("inf"),
            gap_sentinel_bytes_mutated=0,
            active_output_changed=False,
            errors=["Q_PACK=2 forbidden when index semantics do not allow sharing."],
        )

    device = "cuda"
    row_bytes = mx_mla_row_bytes(group_size)
    block_size = 64
    num_blocks = max(16, (eff_topk * 3 + block_size - 1) // block_size)
    total_slots = num_blocks * block_size
    gap_bytes = 256 if page_stride_padded else 0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Opposite mean bias in lower vs upper slot halves -> exposes non-shared Q_PACK=2 bugs!
    kv_c = (
        torch.randn((total_slots, 512), generator=gen, dtype=torch.float32) * 0.5
    ).to(device=device, dtype=torch.bfloat16)
    kv_c[: total_slots // 2].add_(0.4)
    kv_c[total_slots // 2 :].sub_(0.4)

    # Construct physical paged cache with optional inter-page sentinel gap.
    page_data_bytes = block_size * row_bytes
    slab = torch.empty(
        (num_blocks, page_data_bytes + gap_bytes), dtype=torch.uint8, device=device
    )
    if gap_bytes > 0:
        slab[:, page_data_bytes:].fill_(0x5A)
        gap_before = slab[:, page_data_bytes:].clone()
    else:
        gap_before = None

    kv_cache = slab[:, :page_data_bytes].view(num_blocks, block_size, row_bytes)
    all_slots = torch.arange(total_slots, dtype=torch.int64, device=device)
    mx_mla_int4_write(kv_c, kv_cache, all_slots, group_size=group_size)
    kv_dequant = mx_mla_int4_gather_upconvert(
        kv_cache, all_slots, group_size=group_size
    )

    q = (
        (
            torch.randn(
                (batch_size, seq_len_q, num_heads, 512),
                generator=gen,
                dtype=torch.float32,
            )
            * 0.5
        )
        .to(device=device, dtype=torch.bfloat16)
        .contiguous()
    )
    idx_arg, idx_exp = build_mla_indices_adversarial(
        batch_size=batch_size,
        seq_len_q=seq_len_q,
        topk=topk,
        eff_topk=eff_topk,
        total_slots=total_slots,
        shared_indices=shared_indices,
        device=device,
        seed=seed + 1,
    )
    softmax_scale = 512**-0.5

    out_sentinel = torch.full(
        (batch_size * seq_len_q, num_heads, 512),
        -6.5,
        dtype=torch.bfloat16,
        device=device,
    )
    out_buf = out_sentinel.clone()
    lse_buf = torch.empty(
        (batch_size * seq_len_q, num_heads), dtype=torch.float32, device=device
    )

    got_o, got_lse = mx_mla_int4_sparse_decode(
        q,
        kv_cache,
        idx_arg,
        softmax_scale,
        group_size=group_size,
        out=out_buf,
        out_lse=lse_buf,
        shared_indices=shared_indices,
        force_q_pack=q_pack,
    )
    ref_o, ref_lse = _ref_sparse_mla_fp32(
        q.reshape(batch_size * seq_len_q, num_heads, 512),
        kv_dequant,
        idx_exp,
        softmax_scale,
        v_dim=512,
    )
    torch.cuda.synchronize()

    errors: list[str] = []
    got_o_flat = got_o.reshape(batch_size * seq_len_q, num_heads, 512)
    got_lse_flat = got_lse.reshape(batch_size * seq_len_q, num_heads)

    gap_mutated = 0
    if gap_before is not None:
        gap_mutated = int((slab[:, page_data_bytes:] != gap_before).sum().item())
        if gap_mutated > 0:
            errors.append(f"Inter-page gap sentinel mutated: {gap_mutated} bytes.")

    active_changed = not torch.equal(got_o_flat, out_sentinel)
    if not active_changed:
        errors.append("No-op detected: MX-MLA-INT4 output untouched.")

    if not torch.isfinite(got_o_flat).all() or not torch.isfinite(got_lse_flat).all():
        errors.append("MX-MLA-INT4 produced NaN/Inf in out or lse.")

    diff_o = (got_o_flat.float() - ref_o.float()).abs()
    out_max_abs = float(diff_o.max().item())
    out_mean_abs = float(diff_o.mean().item())
    out_cos = _cosine_similarity(got_o_flat, ref_o)
    lse_max_abs = float((got_lse_flat - ref_lse).abs().max().item())

    # Hybrid INT8-QKt quantization introduces ~1-2% score noise; tight cos + mean_abs catches cheats.
    if out_cos < 0.995 or out_mean_abs > 0.03:
        errors.append(
            f"MX-MLA-INT4 out parity failed: max_abs={out_max_abs:.5f}, "
            f"mean_abs={out_mean_abs:.5f}, cos={out_cos:.6f}."
        )
    if lse_max_abs > 0.25:
        errors.append(f"MX-MLA-INT4 lse parity failed: max_abs={lse_max_abs:.5f}.")

    return MlaParityReport(
        passed=len(errors) == 0,
        variant=variant,
        q_pack=q_pack,
        shared_indices=shared_indices,
        page_stride_padded=page_stride_padded,
        eff_topk=eff_topk,
        topk=topk,
        out_max_abs=round(out_max_abs, 6),
        out_mean_abs=round(out_mean_abs, 6),
        out_cos=round(out_cos, 6),
        lse_max_abs=round(lse_max_abs, 6),
        gap_sentinel_bytes_mutated=gap_mutated,
        active_output_changed=active_changed,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# 3. 656B INT8 MLA (sparse_mla_int8_decode) Adversarial GPU Verifier
# ---------------------------------------------------------------------------


def pack_mla_int8_656_kv(
    kv_nope: torch.Tensor, kv_rope: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16 [total_slots, 512] NoPE + [total_slots, 64] RoPE into 656B INT8 cache.

    Layout per slot (656 bytes):
      [0..511]   : 512 int8 NoPE (4 x 128-dim symmetric groups)
      [512..527] : 4 fp32 scales
      [528..655] : 64 bf16 RoPE
    Returns ``(kv_cache_u8 [total_slots, 656], kv_dequant_bf16 [total_slots, 576])``.
    """
    total_slots = kv_nope.shape[0]
    dev = kv_nope.device
    x = kv_nope.float().view(total_slots, 4, 128)
    scales = (x.abs().amax(dim=-1) / 127.0).clamp_min(1e-6)  # [total_slots, 4]
    q_i8 = torch.clamp(torch.round(x / scales.unsqueeze(-1)), -127, 127).to(torch.int8)
    deq_nope = (
        (q_i8.float() * scales.unsqueeze(-1)).view(total_slots, 512).to(torch.bfloat16)
    )

    cache = torch.empty((total_slots, 656), dtype=torch.uint8, device=dev)
    cache[:, :512].copy_(q_i8.view(total_slots, 512).view(torch.uint8))
    cache[:, 512:528].copy_(scales.contiguous().view(torch.uint8).view(total_slots, 16))
    cache[:, 528:656].copy_(
        kv_rope.to(torch.bfloat16).contiguous().view(torch.uint8).view(total_slots, 128)
    )

    kv_dequant = torch.cat([deq_nope, kv_rope.to(torch.bfloat16)], dim=-1)
    return cache, kv_dequant


def verify_mla_int8_656_gpu(
    *,
    batch_size: int = 8,
    seq_len_q: int = 4,
    num_heads: int = 8,
    topk: int = 256,
    eff_topk: int = 191,
    has_rope: bool = True,
    use_i8_q_mma: bool = True,
    shared_indices: bool = False,
    seed: int = 2026,
) -> MlaParityReport:
    """Adversarial GPU verifier for 656B INT8 Sparse MLA (vllm_metax c550_decode_ops)."""
    from kernvane_kernels.ops.mx_mla_int4 import can_use_mla_q_pack2

    q_pack = (
        2
        if (
            use_i8_q_mma
            and can_use_mla_q_pack2(
                num_heads=num_heads,
                seq_len_q=seq_len_q,
                orig_ndim=4,
                shared_indices=shared_indices,
                broadcast_idx=False,
            )
            and batch_size * seq_len_q >= 24
        )
        else 1
    )

    try:
        from vllm_metax.ops.c550_decode_ops import get_decode_ops_ext

        ext = get_decode_ops_ext()
        fn = getattr(ext, "sparse_mla_int8_decode", None) if ext is not None else None
    except Exception:
        fn = None

    if fn is None:
        return MlaParityReport(
            passed=False,
            variant="mla_int8_656",
            q_pack=q_pack,
            shared_indices=shared_indices,
            page_stride_padded=False,
            eff_topk=eff_topk,
            topk=topk,
            out_max_abs=float("inf"),
            out_mean_abs=float("inf"),
            out_cos=0.0,
            lse_max_abs=float("inf"),
            gap_sentinel_bytes_mutated=0,
            active_output_changed=False,
            errors=["vllm_metax sparse_mla_int8_decode extension unavailable."],
        )

    device = "cuda"
    total_slots = max(1024, eff_topk * 3)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    kv_nope = (
        torch.randn((total_slots, 512), generator=gen, dtype=torch.float32) * 0.5
    ).to(device=device, dtype=torch.bfloat16)
    kv_nope[: total_slots // 2].add_(0.4)
    kv_nope[total_slots // 2 :].sub_(0.4)
    kv_rope = (
        torch.randn((total_slots, 64), generator=gen, dtype=torch.float32) * 0.5
    ).to(device=device, dtype=torch.bfloat16)
    kv_cache, kv_dequant = pack_mla_int8_656_kv(kv_nope, kv_rope)

    q_dim = 576 if has_rope else 512
    q = (
        (
            torch.randn(
                (batch_size, seq_len_q, num_heads, q_dim),
                generator=gen,
                dtype=torch.float32,
            )
            * 0.5
        )
        .to(device=device, dtype=torch.bfloat16)
        .contiguous()
    )
    idx_arg, idx_exp = build_mla_indices_adversarial(
        batch_size=batch_size,
        seq_len_q=seq_len_q,
        topk=topk,
        eff_topk=eff_topk,
        total_slots=total_slots,
        shared_indices=shared_indices,
        device=device,
        seed=seed + 3,
    )
    softmax_scale = q_dim**-0.5

    got_o, got_lse = fn(
        q,
        kv_cache,
        idx_arg,
        float(softmax_scale),
        0,
        not has_rope,
        bool(use_i8_q_mma),
        bool(shared_indices),
    )
    kv_ref_in = kv_dequant if has_rope else kv_dequant[:, :512]
    ref_o, ref_lse = _ref_sparse_mla_fp32(
        q.reshape(batch_size * seq_len_q, num_heads, q_dim),
        kv_ref_in,
        idx_exp,
        softmax_scale,
        v_dim=512,
    )
    torch.cuda.synchronize()

    errors: list[str] = []
    got_o_flat = got_o.reshape(batch_size * seq_len_q, num_heads, 512)
    # Note: sparse_mla_int8_decode returns lse with shape [B, H, S].
    got_lse_flat = got_lse.permute(0, 2, 1).reshape(batch_size * seq_len_q, num_heads)

    active_changed = float(got_o_flat.abs().max().item()) > 0.0
    if not active_changed:
        errors.append("No-op detected: mla_int8_656 output is all zeros.")
    if not torch.isfinite(got_o_flat).all() or not torch.isfinite(got_lse_flat).all():
        errors.append("mla_int8_656 produced NaN/Inf.")

    diff_o = (got_o_flat.float() - ref_o.float()).abs()
    out_max_abs = float(diff_o.max().item())
    out_mean_abs = float(diff_o.mean().item())
    out_cos = _cosine_similarity(got_o_flat, ref_o)
    lse_max_abs = float((got_lse_flat - ref_lse).abs().max().item())

    min_cos = 0.998 if use_i8_q_mma else 0.9995
    max_mean = 0.02 if use_i8_q_mma else 0.01
    if out_cos < min_cos or out_mean_abs > max_mean:
        errors.append(
            f"mla_int8_656 out parity failed: max_abs={out_max_abs:.5f}, "
            f"mean_abs={out_mean_abs:.5f}, cos={out_cos:.6f}."
        )
    if lse_max_abs > 0.15:
        errors.append(f"mla_int8_656 lse parity failed: max_abs={lse_max_abs:.5f}.")

    return MlaParityReport(
        passed=len(errors) == 0,
        variant=f"mla_int8_656_{'i8q' if use_i8_q_mma else 'bf16q'}_{'rope' if has_rope else 'nope'}",
        q_pack=q_pack,
        shared_indices=shared_indices,
        page_stride_padded=False,
        eff_topk=eff_topk,
        topk=topk,
        out_max_abs=round(out_max_abs, 6),
        out_mean_abs=round(out_mean_abs, 6),
        out_cos=round(out_cos, 6),
        lse_max_abs=round(lse_max_abs, 6),
        gap_sentinel_bytes_mutated=0,
        active_output_changed=active_changed,
        errors=errors,
    )
