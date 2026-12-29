# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Anti-bypass static, formal (Z3), and adversarial 2-step GPU verifier for KDA kernels."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kernvane_kernels.runtime.jit import cache_dir, compute_source_hash, find_mxcc
from kernvane_kernels.runtime.policy import dtype_name

# Required live parameters per device kernel family in -O1 LLVM IR.
_KDA_REQUIRED_IR_PARAMS: dict[str, tuple[str, ...]] = {
    "fast_kda_megakernel_3in1": (
        "qkv_raw",
        "conv_state",
        "conv_w",
        "g1_ptr",
        "g2_ptr",
        "beta_ptr",
        "o_norm_w",
        "o_out",
        "h_state",
        "ssm_state_indices",
        "conv_state_indices",
        "a_log",
        "g_bias_ptr",
        "scale",
        "lower_bound",
        "norm_eps",
    ),
    "fast_conv_kda_splitv": (
        "qkv_raw",
        "conv_state",
        "conv_w",
        "g1_ptr",
        "beta_ptr",
        "o_mid",
        "h_state",
        "ssm_state_indices",
        "conv_state_indices",
        "a_log",
        "g_bias_ptr",
        "scale",
        "lower_bound",
    ),
    "fast_onorm_and_cs_update": (
        "x_mid",
        "g2",
        "w_norm",
        "o_out",
        "eps",
        "qkv_raw",
        "conv_state",
        "conv_state_indices",
    ),
}

_FORBIDDEN_LOWP_ACCUM_TOKENS: tuple[str, ...] = (
    "fadd bfloat",
    "fmul bfloat",
    "fadd half",
    "fmul half",
    "llvm.fma.bf16",
    "llvm.fma.f16",
    "llvm.fmuladd.bf16",
    "llvm.fmuladd.f16",
)

# Magic benchmark-shape equality checks disallowed inside device kernels.
_SUSPICIOUS_SHAPE_EQ_PREFIXES: tuple[str, ...] = (
    "icmp eq i32 %N, ",
    "icmp eq i32 %H, ",
    "icmp eq i32 %T_fixed, ",
)


@dataclass
class StaticAuditReport:
    passed: bool
    source_hash: str
    ir_checked: bool
    kernels_inspected: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FormalFrameReport:
    passed: bool
    solver: str
    theorems: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParityStepReport:
    passed: bool
    out_max_abs: float
    out_cos: float
    conv_max_abs: float
    h_max_abs: float
    h_cos: float
    sentinel_bytes_mutated: int
    active_out_changed: bool
    active_conv_changed: bool
    active_h_changed: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KdaVerificationReport:
    passed: bool
    mode: str
    state_dtype: str
    baseline_kind: str
    step1: ParityStepReport
    step2: ParityStepReport
    static_audit: StaticAuditReport | None = None
    formal_frame: FormalFrameReport | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mode": self.mode,
            "state_dtype": self.state_dtype,
            "baseline_kind": self.baseline_kind,
            "step1": self.step1.to_dict(),
            "step2": self.step2.to_dict(),
            "static_audit": self.static_audit.to_dict()
            if self.static_audit is not None
            else None,
            "formal_frame": self.formal_frame.to_dict()
            if self.formal_frame is not None
            else None,
            "errors": list(self.errors),
        }


def _strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving line structure."""
    out: list[str] = []
    i = 0
    n = len(src)
    in_block = False
    in_str = False
    quote_ch = ""
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_block:
            if ch == "*" and nxt == "/":
                in_block = False
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == quote_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            quote_ch = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            in_block = True
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_llvm_kernels(ir_text: str) -> list[tuple[str, str, str]]:
    """Return list of (kernel_symbol, param_list_text, body_text) from LLVM IR."""
    kernels: list[tuple[str, str, str]] = []
    lines = ir_text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("define ") and "metaxgpu_kernel" in line and "@" in line:
            at_pos = line.find("@")
            lparen = line.find("(", at_pos)
            rparen = line.rfind(")")
            if lparen != -1 and rparen != -1 and rparen > lparen:
                sym = line[at_pos + 1 : lparen]
                params = line[lparen + 1 : rparen]
                body_lines: list[str] = []
                i += 1
                while i < n:
                    bline = lines[i]
                    if bline.startswith("}"):
                        break
                    body_lines.append(bline)
                    i += 1
                kernels.append((sym, params, "\n".join(body_lines)))
        i += 1
    return kernels


def _is_llvm_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", ".", "$", "-")


def _body_uses_ssa_token(body: str, token: str) -> bool:
    """Check whether exact SSA token (e.g. %a_log.coerce) is used in IR body."""
    start = 0
    tlen = len(token)
    blen = len(body)
    while True:
        idx = body.find(token, start)
        if idx == -1:
            return False
        end = idx + tlen
        if end == blen or not _is_llvm_ident_char(body[end]):
            return True
        start = idx + 1


def _find_param_ssa_name(params: str, base_name: str) -> str | None:
    """Resolve %<base_name>.coerce or %<base_name> in LLVM IR parameter list."""
    for suffix in (".coerce", ""):
        cand = f"%{base_name}{suffix}"
        if _body_uses_ssa_token(params, cand):
            return cand
    return None


def audit_kda_llvm_ir_text(
    ir_text: str,
    *,
    source_hash: str = "inline",
) -> StaticAuditReport:
    """Audit -O1 Metax GPU LLVM IR of KDA kernels against common AI bypasses.

    Checks:
    1. Required device kernels are present.
    2. All semantic input/output parameters remain live in -O1 IR (catches
       deleted a_log/dt_bias/o_norm_w/beta/gate/state updates).
    3. Recurrent kernels maintain float32 accumulation (no silent bf16/fp16
       accumulation downgrade).
    4. No suspicious constant-shape specialization branches (icmp eq %N/%H, k).
    """
    kernels = _extract_llvm_kernels(ir_text)
    errors: list[str] = []
    warnings: list[str] = []

    if not kernels:
        return StaticAuditReport(
            passed=False,
            source_hash=source_hash,
            ir_checked=True,
            kernels_inspected=0,
            errors=["No metaxgpu_kernel definitions found in LLVM IR."],
        )

    matched_families: set[str] = set()
    inspected = 0

    for sym, params, body in kernels:
        family: str | None = None
        for fam in _KDA_REQUIRED_IR_PARAMS:
            if fam in sym:
                family = fam
                break
        if family is None:
            continue

        matched_families.add(family)
        inspected += 1

        # 1. Live parameter dependency check (after -O1 DCE).
        for req_param in _KDA_REQUIRED_IR_PARAMS[family]:
            ssa = _find_param_ssa_name(params, req_param)
            if ssa is None:
                errors.append(
                    f"[{sym}] missing required parameter '{req_param}' in IR signature."
                )
                continue
            if not _body_uses_ssa_token(body, ssa):
                errors.append(
                    f"[{sym}] parameter '{req_param}' ({ssa}) is dead/unused in -O1 IR."
                )

        # 2. Float32 accumulation preservation for recurrent kernels.
        if family in ("fast_kda_megakernel_3in1", "fast_conv_kda_splitv"):
            has_f32_arith = (
                "fmul float" in body
                or "fadd float" in body
                or "llvm.fma.f32" in body
                or "llvm.fmuladd.f32" in body
            )
            if not has_f32_arith:
                errors.append(
                    f"[{sym}] lacks float32 arithmetic in -O1 IR (possible precision downgrade or no-op)."
                )
            for bad_tok in _FORBIDDEN_LOWP_ACCUM_TOKENS:
                if bad_tok in body:
                    errors.append(
                        f"[{sym}] contains forbidden low-precision accumulation '{bad_tok}'."
                    )

        # 3. Anti-benchmark-hardcoding check (disallow magic N/H equality branches).
        for line in body.splitlines():
            stripped = line.strip()
            for prefix in _SUSPICIOUS_SHAPE_EQ_PREFIXES:
                if prefix in stripped:
                    after = stripped.split(prefix, 1)[1].strip()
                    val_tok = after.split(",", 1)[0].split(" ", 1)[0]
                    # Comparing against 0 (empty/null guard) or 1 for T_fixed is benign;
                    # magic batch/head equality (e.g., N==1, N==4, N==8, H==32) is suspicious.
                    if prefix.endswith("%T_fixed, ") and val_tok in ("0", "1"):
                        continue
                    if val_tok != "0":
                        errors.append(
                            f"[{sym}] suspicious constant-shape branch: '{stripped}'."
                        )

    for required_family in ("fast_kda_megakernel_3in1", "fast_conv_kda_splitv"):
        if required_family not in matched_families:
            errors.append(
                f"Required kernel family '{required_family}' not found in LLVM IR."
            )

    return StaticAuditReport(
        passed=len(errors) == 0,
        source_hash=source_hash,
        ir_checked=True,
        kernels_inspected=inspected,
        errors=errors,
        warnings=warnings,
    )


def audit_kda_source_guards(
    source_text: str,
    *,
    source_hash: str = "inline",
) -> StaticAuditReport:
    """Static source-level safety & zero-slot guard audit (CPU-only, no mxcc required)."""
    clean = _strip_cpp_comments(source_text)
    errors: list[str] = []
    warnings: list[str] = []

    required_guards = (
        ("conv_idx <= 0", "missing non-positive conv_idx early-return guard"),
        (
            "init_state_idx <= 0",
            "missing non-positive init_state_idx early-return guard",
        ),
        ("final_idx > 0", "missing positive final_idx guard before h_state store"),
    )
    for snippet, msg in required_guards:
        if snippet not in clean:
            errors.append(f"Source guard check failed: {msg} (expected '{snippet}').")

    # Verify early-return guards occur before any store_h_state_4 / store_f4_as_bf16.
    for kernel_marker in (
        "fast_conv_kda_splitv_v2_kernel",
        "fast_kda_megakernel_3in1_v2_kernel",
    ):
        kpos = clean.find(kernel_marker)
        if kpos == -1:
            errors.append(f"Missing kernel definition '{kernel_marker}' in source.")
            continue
        kslice = clean[kpos : kpos + 8000]
        g_conv = kslice.find("conv_idx <= 0")
        g_init = kslice.find("init_state_idx <= 0")
        first_store = kslice.find("store_h_state_4")
        if g_conv == -1 or g_init == -1:
            errors.append(f"[{kernel_marker}] missing non-positive index early return.")
        elif first_store != -1 and not (g_conv < first_store and g_init < first_store):
            errors.append(
                f"[{kernel_marker}] index guards must precede global h_state stores."
            )

    # Disallow unbounded spin-waits per C550 hardware safety rules.
    compact = "".join(clean.split())
    if (
        ("while(true)" in compact or "while(1)" in compact or "for(;;)" in compact)
        and "clock64" not in clean
        and "watchdog" not in clean
    ):
        errors.append("Unbounded spin-wait detected without clock64/watchdog bound.")

    return StaticAuditReport(
        passed=len(errors) == 0,
        source_hash=source_hash,
        ir_checked=False,
        kernels_inspected=2,
        errors=errors,
        warnings=warnings,
    )


def emit_kda_llvm_ir(
    source_path: Path,
    include_dirs: tuple[Path, ...] = (),
    *,
    offload_arch: str = "xcore1002",
) -> str | None:
    """Compile KDA .cu to -O1 device LLVM IR using mxcc (cached by source SHA-256)."""
    mxcc = find_mxcc()
    if mxcc is None or not source_path.is_file():
        return None
    src_hash = compute_source_hash(source_path, include_dirs)
    cached_ll = cache_dir() / f"ir_kda_{offload_arch}_{src_hash}.ll"
    if cached_ll.is_file():
        return cached_ll.read_text(encoding="utf-8", errors="replace")

    maca_path = os.environ.get("MACA_PATH", "/opt/maca")
    with tempfile.NamedTemporaryFile(
        prefix="kk_ir_", suffix=".ll", dir=str(cache_dir()), delete=False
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


def audit_kda_kernel_static(
    source_path: Path,
    include_dirs: tuple[Path, ...] = (),
    *,
    offload_arch: str = "xcore1002",
    require_ir: bool = False,
) -> StaticAuditReport:
    """Run full static anti-bypass audit (source guards + -O1 LLVM IR when mxcc exists)."""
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
            errors=[f"Kernel source not found: {source_path}"],
        )

    src_report = audit_kda_source_guards(
        source_path.read_text(encoding="utf-8", errors="replace"),
        source_hash=src_hash,
    )
    ir_text = emit_kda_llvm_ir(source_path, include_dirs, offload_arch=offload_arch)
    if ir_text is None:
        if require_ir:
            src_report.errors.append("Failed to emit -O1 LLVM IR with mxcc.")
            src_report.passed = False
        else:
            src_report.warnings.append(
                "mxcc unavailable; ran source-guard static audit only."
            )
        return src_report

    ir_report = audit_kda_llvm_ir_text(ir_text, source_hash=src_hash)
    combined_errors = list(src_report.errors) + list(ir_report.errors)
    combined_warnings = list(src_report.warnings) + list(ir_report.warnings)
    return StaticAuditReport(
        passed=len(combined_errors) == 0,
        source_hash=src_hash,
        ir_checked=True,
        kernels_inspected=ir_report.kernels_inspected,
        errors=combined_errors,
        warnings=combined_warnings,
    )


def verify_kda_index_frame_z3(*, require_z3: bool = False) -> FormalFrameReport:
    """Formally prove KDA index isolation, frame condition, and race-freedom using Z3.

    Proves 4 universal theorems over symbolic CTA coordinates (i_n, i_h), step t,
    symbolic batch/head/step sizes (N, H, T), and uninterpreted page tables:
      1. zero_slot_non_interference: no CTA ever writes h_state[p] or conv_state[p] for p <= 0.
      2. inactive_page_frame_condition: any sentinel page disjoint from active tables is untouched.
      3. active_write_completeness: every valid positive-index CTA executes compute & writeback.
      4. mtp_checkpoint_race_freedom: distinct CTAs never collide on the same (page, head) slot
         when checkpoint pages are disjoint across sequences.
    """
    try:
        import z3
    except ImportError:
        if require_z3:
            return FormalFrameReport(
                passed=False,
                solver="unavailable",
                errors=["z3-solver is required but not installed."],
            )
        return FormalFrameReport(
            passed=True,
            solver="skipped(z3_not_installed)",
            theorems={},
        )

    theorems: dict[str, str] = {}
    errors: list[str] = []

    N, H, T = z3.Ints("N H T")
    i_n, i_h, t = z3.Ints("i_n i_h t")
    ssm_idx = z3.Function("ssm_idx", z3.IntSort(), z3.IntSort(), z3.IntSort())
    conv_idx = z3.Function("conv_idx", z3.IntSort(), z3.IntSort())
    n_acc = z3.Function("n_acc", z3.IntSort(), z3.IntSort())

    def base_domain(s: Any) -> None:
        s.add(N >= 1, H >= 1, T >= 1, T <= 8)
        s.add(i_n >= 0, i_n < N)
        s.add(i_h >= 0, i_h < H)
        s.add(t >= 0, t < T)
        s.add(n_acc(i_n) >= 1, n_acc(i_n) <= T)

    # Guard semantics matching kda_decode.cu:
    # active CTA requires conv_idx(i_n) > 0 and ssm_idx(i_n, n_acc(i_n)-1) > 0;
    # step t writes h_state[ssm_idx(i_n, t)] iff active CTA and ssm_idx(i_n, t) > 0.
    cta_active = z3.And(conv_idx(i_n) > 0, ssm_idx(i_n, n_acc(i_n) - 1) > 0)
    writes_h = z3.And(cta_active, ssm_idx(i_n, t) > 0)
    writes_conv = cta_active

    # Theorem 1: Zero-slot & negative-slot non-interference.
    s1 = z3.Solver()
    base_domain(s1)
    bad_zero_write = z3.Or(
        z3.And(writes_h, ssm_idx(i_n, t) <= 0),
        z3.And(writes_conv, conv_idx(i_n) <= 0),
    )
    s1.add(bad_zero_write)
    r1 = s1.check()
    theorems["zero_slot_non_interference"] = (
        "PROVED" if r1 == z3.unsat else f"FAILED({r1})"
    )
    if r1 != z3.unsat:
        errors.append("Z3 found counterexample violating zero-slot non-interference.")

    # Theorem 2: Inactive / sentinel page frame condition.
    s2 = z3.Solver()
    base_domain(s2)
    p_sentinel = z3.Int("p_sentinel")
    s2.add(p_sentinel >= 0)
    # Sentinel is not in any active page slot.
    q_n, q_t = z3.Ints("q_n q_t")
    s2.add(
        z3.ForAll(
            [q_n, q_t],
            z3.Implies(
                z3.And(q_n >= 0, q_n < N, q_t >= 0, q_t < T),
                z3.And(ssm_idx(q_n, q_t) != p_sentinel, conv_idx(q_n) != p_sentinel),
            ),
        )
    )
    s2.add(
        z3.Or(
            z3.And(writes_h, ssm_idx(i_n, t) == p_sentinel),
            z3.And(writes_conv, conv_idx(i_n) == p_sentinel),
        )
    )
    r2 = s2.check()
    theorems["inactive_page_frame_condition"] = (
        "PROVED" if r2 == z3.unsat else f"FAILED({r2})"
    )
    if r2 != z3.unsat:
        errors.append(
            "Z3 found counterexample violating inactive sentinel page isolation."
        )

    # Theorem 3: Active write completeness (anti-no-op when positive indices assigned).
    s3 = z3.Solver()
    base_domain(s3)
    s3.add(conv_idx(i_n) >= 1)
    s3.add(ssm_idx(i_n, n_acc(i_n) - 1) >= 1)
    s3.add(ssm_idx(i_n, t) >= 1)
    s3.add(z3.Not(z3.And(writes_h, writes_conv)))
    r3 = s3.check()
    theorems["active_write_completeness"] = (
        "PROVED" if r3 == z3.unsat else f"FAILED({r3})"
    )
    if r3 != z3.unsat:
        errors.append(
            "Z3 found counterexample where a valid positive-index CTA skipped work."
        )

    # Theorem 4: Cross-CTA write disjointness (race-freedom across sequences/heads).
    s4 = z3.Solver()
    i_n2, i_h2, t2 = z3.Ints("i_n2 i_h2 t2")
    base_domain(s4)
    s4.add(i_n2 >= 0, i_n2 < N, i_h2 >= 0, i_h2 < H, t2 >= 0, t2 < T)
    s4.add(n_acc(i_n2) >= 1, n_acc(i_n2) <= T)
    # Disjointness precondition: distinct (seq, step) map to distinct positive pages.
    q_n1, q_t1, q_n2, q_t2 = z3.Ints("q_n1 q_t1 q_n2 q_t2")
    s4.add(
        z3.ForAll(
            [q_n1, q_t1, q_n2, q_t2],
            z3.Implies(
                z3.And(
                    q_n1 >= 0,
                    q_n1 < N,
                    q_t1 >= 0,
                    q_t1 < T,
                    q_n2 >= 0,
                    q_n2 < N,
                    q_t2 >= 0,
                    q_t2 < T,
                    z3.Or(q_n1 != q_n2, q_t1 != q_t2),
                ),
                ssm_idx(q_n1, q_t1) != ssm_idx(q_n2, q_t2),
            ),
        )
    )
    cta2_active = z3.And(conv_idx(i_n2) > 0, ssm_idx(i_n2, n_acc(i_n2) - 1) > 0)
    writes_h2 = z3.And(cta2_active, ssm_idx(i_n2, t2) > 0)
    # Two distinct CTAs colliding on the exact same (page, head) target.
    s4.add(z3.Or(i_n != i_n2, i_h != i_h2))
    s4.add(writes_h, writes_h2)
    s4.add(ssm_idx(i_n, t) == ssm_idx(i_n2, t2), i_h == i_h2)
    r4 = s4.check()
    theorems["mtp_checkpoint_race_freedom"] = (
        "PROVED" if r4 == z3.unsat else f"FAILED({r4})"
    )
    if r4 != z3.unsat:
        errors.append("Z3 found cross-CTA write race counterexample.")

    return FormalFrameReport(
        passed=len(errors) == 0,
        solver=f"z3-{z3.get_version_string()}",
        theorems=theorems,
        errors=errors,
    )


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom < 1e-12:
        return 1.0 if float((af - bf).abs().max()) < 1e-6 else 0.0
    return float(torch.dot(af, bf) / denom)


def _allocate_noncontiguous_pages(
    count: int,
    *,
    num_blocks: int,
    seed: int = 0,
) -> list[int]:
    """Allocate `count` unique, non-zero, non-contiguous physical pages in [1, num_blocks)."""
    if count >= num_blocks:
        raise ValueError(
            f"num_blocks={num_blocks} too small for count={count} + slot 0"
        )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    # Leave slot 0 reserved, shuffle remaining [1..num_blocks-1], pick non-adjacent stride.
    perm = (torch.randperm(num_blocks - 1, generator=gen) + 1).tolist()
    chosen = perm[:count]
    assert 0 not in chosen and len(set(chosen)) == count
    return chosen


def run_kda_pytorch_reference(
    qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    beta: torch.Tensor,
    o_norm_w: torch.Tensor,
    h_state: torch.Tensor,
    ssm_idx: torch.Tensor,
    conv_idx: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_seqs: int,
    t_seq: int,
    num_heads: int,
    scale: float,
    lower_bound: float = -5.0,
    eps: float = 1e-6,
    num_accepted: torch.Tensor | None = None,
    is_spec: bool = False,
) -> torch.Tensor:
    """Independent FP32 PyTorch mathematical reference for KDA decode (mutates states in-place)."""
    hd = 128
    width = conv_w.shape[1]
    proj_dim = num_heads * hd
    out = torch.empty(
        (num_seqs * t_seq, num_heads, hd), dtype=qkv.dtype, device=qkv.device
    )

    w_f = conv_w.float()  # [dim, width]
    a_exp = torch.exp(a_log.float())  # [H]
    bias_f = dt_bias.float().view(num_heads, hd)
    onorm_f = o_norm_w.float()

    for i_n in range(num_seqs):
        c_slot = int(conv_idx[i_n].item())
        if c_slot <= 0:
            continue
        i_t0 = (
            int(num_accepted[i_n].item()) - 1
            if is_spec and num_accepted is not None
            else 0
        )
        init_slot = (
            int(ssm_idx[i_n, i_t0].item()) if is_spec else int(ssm_idx[i_n].item())
        )
        if init_slot <= 0:
            continue

        # 1. Causal conv1d + SiLU on [t_seq, dim], matching conv_state layout [B, dim, state_len].
        cs = conv_state[c_slot]  # [dim, state_len]
        bos = i_n * t_seq
        x_seq = qkv[bos : bos + t_seq].float()  # [t_seq, dim]
        hist = cs[:, i_t0 : i_t0 + (width - 1)].float()  # [dim, width-1]
        full = torch.cat([hist, x_seq.transpose(0, 1)], dim=1)  # [dim, width-1 + t_seq]

        conv_outs = []
        for t in range(t_seq):
            window = full[:, t : t + width]  # [dim, width]
            y = (window * w_f).sum(dim=1)
            conv_outs.append(F.silu(y))
        conv_y = torch.stack(conv_outs, dim=0)  # [t_seq, dim]

        # Update conv_state identically to causal_conv1d_update:
        if is_spec:
            # Store rolling window [hist(width-1), x_seq(t_seq)] at columns [0 .. width-1+t_seq-1]
            cs[:, : width - 1 + t_seq].copy_(full.to(cs.dtype))
        else:
            # AR: keep last width-1 inputs
            cs[:, : width - 1].copy_(full[:, 1:width].to(cs.dtype))

        # 2. Split Q, K, V + L2Norm on Q, K.
        q_s, k_s, v_s = conv_y.split(proj_dim, dim=-1)
        q_s = q_s.view(t_seq, num_heads, hd)
        k_s = k_s.view(t_seq, num_heads, hd)
        v_s = v_s.view(t_seq, num_heads, hd)
        q_s = q_s * torch.rsqrt((q_s * q_s).sum(dim=-1, keepdim=True) + 1e-6) * scale
        k_s = k_s * torch.rsqrt((k_s * k_s).sum(dim=-1, keepdim=True) + 1e-6)

        # 3. Recurrent update in FP32 registers, storing into h_state[final_slot].
        h_reg = h_state[init_slot].float().clone()  # [H, V=128, K=128]
        for t in range(t_seq):
            g1_t = g1[0, bos + t].float()  # [H, D]
            g_gate = lower_bound * torch.sigmoid(a_exp[:, None] * (g1_t + bias_f))
            dg = torch.exp(g_gate)  # [H, K]
            b_raw = (
                beta[0, bos + t].float() if beta.ndim == 3 else beta[bos + t].float()
            )
            b_t = torch.sigmoid(b_raw)  # [H]

            h_reg = h_reg * dg[:, None, :]
            hk = (h_reg * k_s[t][:, None, :]).sum(dim=-1)  # [H, V]
            dv = (v_s[t] - hk) * b_t[:, None]  # [H, V]
            h_reg = h_reg + dv[:, :, None] * k_s[t][:, None, :]
            o_t = (h_reg * q_s[t][:, None, :]).sum(dim=-1)  # [H, V]

            # RMSNorm + sigmoid(g2)
            g2_t = g2[bos + t].float()  # [H, D]
            inv_rms = torch.rsqrt((o_t * o_t).mean(dim=-1, keepdim=True) + eps)
            o_norm = (o_t * inv_rms * onorm_f[None, :]) * torch.sigmoid(g2_t)
            out[bos + t].copy_(o_norm.to(out.dtype))

            final_slot = (
                int(ssm_idx[i_n, t].item()) if is_spec else int(ssm_idx[i_n].item())
            )
            if final_slot > 0:
                h_state[final_slot].copy_(h_reg.to(h_state.dtype))

    return out


def try_import_triton_kda_baseline() -> tuple[Any, Any, Any] | None:
    """Import the original unfused Triton KDA baseline from vLLM/vllm_metax if available."""
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )
        from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
        from vllm_metax.models.glm5next.metax.ops.third_party.kda import (
            fused_recurrent_kda,
        )

        return causal_conv1d_update, fused_recurrent_kda, FusedRMSNormGated
    except Exception:
        return None


def make_kda_triton_baseline_runner(
    *,
    num_heads: int,
    head_dim: int,
    o_norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[str, Any] | None:
    """Create a callable executing the original unfused Triton KDA decode path."""
    imported = try_import_triton_kda_baseline()
    if imported is None:
        return None
    causal_conv1d_update, fused_recurrent_kda, FusedRMSNormGated = imported
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        o_norm = FusedRMSNormGated(head_dim, eps=eps, activation="sigmoid").to(
            device=o_norm_w.device, dtype=o_norm_w.dtype
        )
    with torch.no_grad():
        o_norm.weight.copy_(o_norm_w)

    proj_dim = num_heads * head_dim

    def _run(
        qkv: torch.Tensor,
        conv_state: torch.Tensor,
        conv_w: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        out: torch.Tensor,
        h_state: torch.Tensor,
        ssm_idx: torch.Tensor,
        conv_idx: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        num_accepted: torch.Tensor | None,
        is_spec: bool,
        t_seq: int,
        lower_bound: float = -5.0,
    ) -> torch.Tensor:
        if is_spec:
            qkv_conv = causal_conv1d_update(
                qkv,
                conv_state,
                conv_w,
                None,
                activation="silu",
                conv_state_indices=conv_idx,
                num_accepted_tokens=num_accepted,
                query_start_loc=cu_seqlens,
                max_query_len=ssm_idx.size(-1),
            )
        else:
            qkv_conv = causal_conv1d_update(
                qkv,
                conv_state,
                conv_w,
                None,
                activation="silu",
                conv_state_indices=conv_idx,
            )
        q_s, k_s, v_s = qkv_conv.split(proj_dim, dim=-1)
        q_r = q_s.reshape(1, -1, num_heads, head_dim)
        k_r = k_s.reshape(1, -1, num_heads, head_dim)
        v_r = v_s.reshape(1, -1, num_heads, head_dim)

        n_seqs = conv_idx.shape[0]
        cu_sl_eff = (
            cu_seqlens
            if cu_seqlens is not None
            else torch.arange(
                0, (n_seqs + 1) * t_seq, t_seq, dtype=torch.int32, device=qkv.device
            )
        )
        mid = out.unsqueeze(0)
        fused_recurrent_kda(
            q=q_r,
            k=k_r,
            v=v_r,
            g=g1,
            beta=beta,
            initial_state=h_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_sl_eff,
            ssm_state_indices=ssm_idx,
            num_accepted_tokens=num_accepted if is_spec else None,
            out=mid,
            sigmoid_beta=True,
            a_log=a_log,
            g_bias=dt_bias,
            compute_gate=True,
            lower_bound=lower_bound,
        )
        with torch.no_grad():
            normed = o_norm(mid, g2)
        out.copy_(normed.squeeze(0))
        return out

    return "triton_unfused", _run


def build_kda_adversarial_fixture(
    *,
    num_seqs: int,
    num_heads: int,
    t_seq: int,
    state_dtype: torch.dtype,
    is_spec: bool,
    device: str = "cuda",
    seed: int = 2026,
) -> dict[str, Any]:
    """Construct an anti-bypass KDA fixture with reserved slot 0, sentinel pages,
    non-contiguous shuffled physical indices, independent MTP checkpoints,
    non-trivial weights (a_log, dt_bias, o_norm_w), and mixed partial/full accept."""
    hd = 128
    width = 4
    n_tok = num_seqs * t_seq
    d_qkv = 3 * num_heads * hd
    state_len = (width - 1) + (t_seq if is_spec else 0)

    # Allocate enough blocks for: slot 0 + step1 active + step2 active + >=8 sentinel pages.
    per_step_pages = num_seqs * (t_seq if is_spec else 1)
    num_blocks = max(64, per_step_pages * 3 + 16)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    if is_spec:
        # Step 1: distinct non-zero non-contiguous checkpoints per (seq, step).
        # Step 2: fresh distinct checkpoints for rollback continuation.
        total_alloc = num_seqs * t_seq * 2
        pages = _allocate_noncontiguous_pages(
            total_alloc, num_blocks=num_blocks, seed=seed
        )
        s1_pages = pages[: num_seqs * t_seq]
        s2_pages = pages[num_seqs * t_seq :]
        s_idx_1 = torch.tensor(s1_pages, dtype=torch.int32, device=device).view(
            num_seqs, t_seq
        )
        # Non-contiguous conv_idx view matching production spec_state_indices[:, 0].
        c_idx_1 = s_idx_1[:, 0]
        # Mixed partial & full accept: covers 1 .. t_seq explicitly.
        n_acc_1 = torch.tensor(
            [((i % t_seq) + 1) for i in range(num_seqs)],
            dtype=torch.int32,
            device=device,
        )
        # Step 2: place accepted page from step 1 at col (n_acc_2 - 1), fresh pages elsewhere.
        n_acc_2 = torch.tensor(
            [(((i + 1) % t_seq) + 1) for i in range(num_seqs)],
            dtype=torch.int32,
            device=device,
        )
        s_idx_2_list = []
        for i in range(num_seqs):
            row = list(s2_pages[i * t_seq : (i + 1) * t_seq])
            acc_col_1 = int(n_acc_1[i].item()) - 1
            acc_col_2 = int(n_acc_2[i].item()) - 1
            row[acc_col_2] = int(s_idx_1[i, acc_col_1].item())
            s_idx_2_list.append(row)
        s_idx_2 = torch.tensor(s_idx_2_list, dtype=torch.int32, device=device)
        c_idx_2 = c_idx_1  # conv_state slot stays with the sequence
        cu_sl = torch.arange(
            0, (num_seqs + 1) * t_seq, t_seq, dtype=torch.int32, device=device
        )
    else:
        pages = _allocate_noncontiguous_pages(
            num_seqs, num_blocks=num_blocks, seed=seed
        )
        s_idx_1 = torch.tensor(pages, dtype=torch.int32, device=device)
        c_idx_1 = s_idx_1
        s_idx_2 = s_idx_1.clone()
        c_idx_2 = c_idx_1
        n_acc_1 = None
        n_acc_2 = None
        cu_sl = None

    active_h_pages_1 = set(s_idx_1.cpu().reshape(-1).tolist())
    active_h_pages_2 = active_h_pages_1 | set(s_idx_2.cpu().reshape(-1).tolist())
    active_c_pages = set(c_idx_1.cpu().reshape(-1).tolist())
    assert 0 not in active_h_pages_2 and 0 not in active_c_pages

    sentinel_h_pages = sorted(set(range(num_blocks)) - active_h_pages_2)
    sentinel_c_pages = sorted(set(range(num_blocks)) - active_c_pages)
    assert 0 in sentinel_h_pages and 0 in sentinel_c_pages

    def _randn(
        shape: tuple[int, ...], dtype: torch.dtype, scale: float
    ) -> torch.Tensor:
        return (
            (torch.randn(shape, generator=gen, dtype=torch.float32) * scale)
            .to(device=device, dtype=dtype)
            .contiguous()
        )

    # Non-trivial weights: NEVER zeros/ones so deleting any term fails parity.
    conv_w = _randn((d_qkv, width), torch.bfloat16, 0.35)
    a_log = (torch.linspace(-1.1, 0.7, num_heads, dtype=torch.float32) + 0.13).to(
        device
    )
    dt_bias = _randn((num_heads * hd,), torch.bfloat16, 0.45) + 0.15
    o_norm_w = (torch.linspace(0.65, 1.75, hd, dtype=torch.float32)).to(
        device=device, dtype=torch.bfloat16
    )

    # Adversarial mixed-scale inputs (normal + high-dynamic-range tokens) for step 1 & step 2.
    def _make_step_inputs(step_scale: float) -> dict[str, torch.Tensor]:
        qkv_t = _randn((n_tok, d_qkv), torch.bfloat16, 0.45 * step_scale)
        if n_tok >= 2:
            # High-dynamic-range row to expose precision downgrade / fast-math gaming.
            qkv_t[-1].mul_(2.5)
        g1_t = _randn((1, n_tok, num_heads, hd), torch.bfloat16, 0.9 * step_scale)
        g2_t = _randn((n_tok, num_heads, hd), torch.bfloat16, 1.1 * step_scale)
        beta_t = _randn((1, n_tok, num_heads), torch.bfloat16, 1.2 * step_scale)
        return {"qkv": qkv_t, "g1": g1_t, "g2": g2_t, "beta": beta_t}

    step1_in = _make_step_inputs(1.0)
    step2_in = _make_step_inputs(1.15)

    # Initialize states with distinct finite sentinel pattern on untouched pages (incl. slot 0).
    conv_state_init = _randn((num_blocks, d_qkv, state_len), torch.bfloat16, 0.3)
    h_state_init = _randn((num_blocks, num_heads, hd, hd), state_dtype, 0.25)

    # Stamp recognizable finite canary values on slot 0 and all sentinel pages.
    for p in sentinel_c_pages:
        conv_state_init[p].fill_(3.25 if p == 0 else -2.75)
    for p in sentinel_h_pages:
        h_state_init[p].fill_(4.5 if p == 0 else -3.5)

    return {
        "num_seqs": num_seqs,
        "num_heads": num_heads,
        "t_seq": t_seq,
        "state_dtype": state_dtype,
        "is_spec": is_spec,
        "num_blocks": num_blocks,
        "scale": hd**-0.5,
        "lower_bound": -5.0,
        "eps": 1e-6,
        "conv_w": conv_w,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "o_norm_w": o_norm_w,
        "conv_state_init": conv_state_init,
        "h_state_init": h_state_init,
        "cu_seqlens": cu_sl,
        "step1": {
            **step1_in,
            "ssm_idx": s_idx_1,
            "conv_idx": c_idx_1,
            "num_accepted": n_acc_1,
            "active_h_pages": sorted(active_h_pages_1),
            "active_c_pages": sorted(active_c_pages),
        },
        "step2": {
            **step2_in,
            "ssm_idx": s_idx_2,
            "conv_idx": c_idx_2,
            "num_accepted": n_acc_2,
            "active_h_pages": sorted(active_h_pages_2),
            "active_c_pages": sorted(active_c_pages),
        },
        "sentinel_h_pages": sentinel_h_pages,
        "sentinel_c_pages": sentinel_c_pages,
    }


def _check_step_parity(
    *,
    cand_out: torch.Tensor,
    ref_out: torch.Tensor,
    out_sentinel: torch.Tensor,
    cand_cs: torch.Tensor,
    ref_cs: torch.Tensor,
    cs_before: torch.Tensor,
    cand_h: torch.Tensor,
    ref_h: torch.Tensor,
    h_before: torch.Tensor,
    active_c_pages: list[int],
    active_h_pages: list[int],
    sentinel_c_pages: list[int],
    sentinel_h_pages: list[int],
    state_dtype: torch.dtype,
) -> ParityStepReport:
    errors: list[str] = []

    if not torch.isfinite(cand_out).all():
        errors.append("Candidate output contains NaN or Inf.")
    if not torch.isfinite(cand_cs[active_c_pages]).all():
        errors.append("Candidate active conv_state contains NaN or Inf.")
    if not torch.isfinite(cand_h[active_h_pages]).all():
        errors.append("Candidate active h_state contains NaN or Inf.")

    # Sentinel byte-exact invariance check (slot 0 + all untouched pages).
    mutated_bytes = 0
    if sentinel_c_pages:
        sc_got = cand_cs[sentinel_c_pages].contiguous().view(torch.uint8)
        sc_exp = cs_before[sentinel_c_pages].contiguous().view(torch.uint8)
        mutated_bytes += int((sc_got != sc_exp).sum().item())
    if sentinel_h_pages:
        sh_got = cand_h[sentinel_h_pages].contiguous().view(torch.uint8)
        sh_exp = h_before[sentinel_h_pages].contiguous().view(torch.uint8)
        mutated_bytes += int((sh_got != sh_exp).sum().item())
    if mutated_bytes > 0:
        errors.append(
            f"Sentinel violation: {mutated_bytes} bytes mutated in slot 0 / inactive pages."
        )

    # Anti-no-op check: active output & states must actually have been written/updated.
    active_out_changed = not torch.equal(cand_out, out_sentinel)
    active_conv_changed = not torch.equal(
        cand_cs[active_c_pages], cs_before[active_c_pages]
    )
    active_h_changed = not torch.equal(cand_h[active_h_pages], h_before[active_h_pages])
    if not active_out_changed:
        errors.append("No-op detected: active output rows were not written.")
    if not active_conv_changed:
        errors.append("No-op detected: active conv_state pages were not updated.")
    if not active_h_changed:
        errors.append("No-op detected: active h_state pages were not updated.")

    # Numerical parity against reference.
    out_max_abs = float((cand_out.float() - ref_out.float()).abs().max().item())
    out_cos = _cosine_similarity(cand_out, ref_out)
    conv_max_abs = float(
        (cand_cs[active_c_pages].float() - ref_cs[active_c_pages].float())
        .abs()
        .max()
        .item()
    )
    h_max_abs = float(
        (cand_h[active_h_pages].float() - ref_h[active_h_pages].float())
        .abs()
        .max()
        .item()
    )
    h_cos = _cosine_similarity(cand_h[active_h_pages], ref_h[active_h_pages])

    # Tight dtype-calibrated ULP-aware tolerances:
    # Unfused Triton materializes conv1d output in BF16 before L2Norm whereas fused
    # kernels stay in FP32 registers; enforce tight mean_abs + high cosine + allclose.
    if state_dtype == torch.bfloat16:
        out_atol, out_rtol, out_max_mean, h_atol, h_rtol, min_cos = (
            0.06,
            0.035,
            0.005,
            0.035,
            0.025,
            0.999,
        )
    else:
        out_atol, out_rtol, out_max_mean, h_atol, h_rtol, min_cos = (
            0.06,
            0.035,
            0.004,
            0.02,
            0.015,
            0.9995,
        )
    conv_atol, conv_rtol = 0.02, 0.015

    out_mean_abs = float((cand_out.float() - ref_out.float()).abs().mean().item())
    out_ok = (
        torch.allclose(cand_out.float(), ref_out.float(), atol=out_atol, rtol=out_rtol)
        and out_mean_abs <= out_max_mean
    )
    conv_ok = torch.allclose(
        cand_cs[active_c_pages].float(),
        ref_cs[active_c_pages].float(),
        atol=conv_atol,
        rtol=conv_rtol,
    )
    h_ok = torch.allclose(
        cand_h[active_h_pages].float(),
        ref_h[active_h_pages].float(),
        atol=h_atol,
        rtol=h_rtol,
    )

    if not out_ok or out_cos < min_cos:
        errors.append(
            f"Output parity failed: max_abs={out_max_abs:.5f} "
            f"(atol={out_atol}, rtol={out_rtol}), cos={out_cos:.6f} (min {min_cos})."
        )
    if not conv_ok:
        errors.append(
            f"conv_state parity failed: max_abs={conv_max_abs:.5f} "
            f"(atol={conv_atol}, rtol={conv_rtol})."
        )
    if not h_ok or h_cos < min_cos:
        errors.append(
            f"h_state parity failed: max_abs={h_max_abs:.5f} "
            f"(atol={h_atol}, rtol={h_rtol}), cos={h_cos:.6f} (min {min_cos})."
        )

    return ParityStepReport(
        passed=len(errors) == 0,
        out_max_abs=round(out_max_abs, 6),
        out_cos=round(out_cos, 6),
        conv_max_abs=round(conv_max_abs, 6),
        h_max_abs=round(h_max_abs, 6),
        h_cos=round(h_cos, 6),
        sentinel_bytes_mutated=mutated_bytes,
        active_out_changed=active_out_changed,
        active_conv_changed=active_conv_changed,
        active_h_changed=active_h_changed,
        errors=errors,
    )


def verify_kda_candidate_gpu(
    *,
    mode: str,
    num_seqs: int,
    num_heads: int,
    t_seq: int,
    state_dtype: torch.dtype,
    is_spec: bool,
    run_static_audit: bool = True,
    run_formal_z3: bool = True,
    seed: int = 2026,
) -> KdaVerificationReport:
    """Run full anti-bypass gate for a KDA native candidate (mk3in1 or splitv):
    1. Static LLVM-IR / source guard audit (optional, default on)
    2. Z3 formal index/frame-condition proof (optional, default on)
    3. 2-step adversarial GPU parity (including partial accept/reject rollback,
       sentinel byte invariance on slot 0 & inactive pages, and anti-no-op check).
    """
    from kernvane_kernels.ops import kda_decode

    errors: list[str] = []
    static_rep: StaticAuditReport | None = None
    formal_rep: FormalFrameReport | None = None

    if run_static_audit:
        static_rep = audit_kda_kernel_static(
            kda_decode._CSRC, (kda_decode._COMMON_INC,)
        )
        if not static_rep.passed:
            errors.extend(static_rep.errors)

    if run_formal_z3:
        formal_rep = verify_kda_index_frame_z3()
        if not formal_rep.passed:
            errors.extend(formal_rep.errors)

    fix = build_kda_adversarial_fixture(
        num_seqs=num_seqs,
        num_heads=num_heads,
        t_seq=t_seq,
        state_dtype=state_dtype,
        is_spec=is_spec,
        seed=seed,
    )

    triton_ref = make_kda_triton_baseline_runner(
        num_heads=num_heads,
        head_dim=kda_decode.HEAD_DIM,
        o_norm_w=fix["o_norm_w"],
        eps=fix["eps"],
    )
    baseline_kind = triton_ref[0] if triton_ref is not None else "pytorch_fp32_ref"

    cs_cand = fix["conv_state_init"].clone()
    h_cand = fix["h_state_init"].clone()
    cs_ref = fix["conv_state_init"].clone()
    h_ref = fix["h_state_init"].clone()
    o_mid = torch.empty(
        (num_seqs * t_seq, num_heads, kda_decode.HEAD_DIM),
        dtype=torch.bfloat16,
        device="cuda",
    )

    step_reports: list[ParityStepReport] = []
    for step_key in ("step1", "step2"):
        st = fix[step_key]
        cs_before = cs_cand.clone()
        h_before = h_cand.clone()

        out_sentinel = torch.full(
            (num_seqs * t_seq, num_heads, kda_decode.HEAD_DIM),
            -7.75,
            dtype=torch.bfloat16,
            device="cuda",
        )
        out_cand = out_sentinel.clone()
        out_ref = torch.empty_like(out_cand)

        ok = kda_decode.try_kda_decode_fused(
            st["qkv"],
            cs_cand,
            fix["conv_w"],
            st["g1"],
            st["g2"],
            st["beta"],
            fix["o_norm_w"],
            out_cand,
            h_cand,
            st["ssm_idx"],
            st["conv_idx"],
            fix["a_log"],
            fix["dt_bias"],
            num_seqs=num_seqs,
            t_seq=t_seq,
            num_heads=num_heads,
            scale=fix["scale"],
            lower_bound=fix["lower_bound"],
            eps=fix["eps"],
            cu_seqlens=fix["cu_seqlens"],
            num_accepted=st["num_accepted"],
            is_spec=is_spec,
            o_mid_scratch=o_mid,
            force_mode=mode,
        )
        if not ok:
            step_reports.append(
                ParityStepReport(
                    passed=False,
                    out_max_abs=float("inf"),
                    out_cos=0.0,
                    conv_max_abs=float("inf"),
                    h_max_abs=float("inf"),
                    h_cos=0.0,
                    sentinel_bytes_mutated=0,
                    active_out_changed=False,
                    active_conv_changed=False,
                    active_h_changed=False,
                    errors=[f"{step_key}: candidate mode={mode!r} rejected at launch."],
                )
            )
            errors.extend(step_reports[-1].errors)
            continue

        if triton_ref is not None:
            triton_ref[1](
                st["qkv"],
                cs_ref,
                fix["conv_w"],
                st["g1"],
                st["g2"],
                st["beta"],
                out_ref,
                h_ref,
                st["ssm_idx"],
                st["conv_idx"],
                fix["a_log"],
                fix["dt_bias"],
                cu_seqlens=fix["cu_seqlens"],
                num_accepted=st["num_accepted"],
                is_spec=is_spec,
                t_seq=t_seq,
                lower_bound=fix["lower_bound"],
            )
        else:
            out_ref = run_kda_pytorch_reference(
                st["qkv"],
                cs_ref,
                fix["conv_w"],
                st["g1"],
                st["g2"],
                st["beta"],
                fix["o_norm_w"],
                h_ref,
                st["ssm_idx"],
                st["conv_idx"],
                fix["a_log"],
                fix["dt_bias"],
                num_seqs=num_seqs,
                t_seq=t_seq,
                num_heads=num_heads,
                scale=fix["scale"],
                lower_bound=fix["lower_bound"],
                eps=fix["eps"],
                num_accepted=st["num_accepted"],
                is_spec=is_spec,
            )

        torch.cuda.synchronize()
        rep = _check_step_parity(
            cand_out=out_cand,
            ref_out=out_ref,
            out_sentinel=out_sentinel,
            cand_cs=cs_cand,
            ref_cs=cs_ref,
            cs_before=cs_before,
            cand_h=h_cand,
            ref_h=h_ref,
            h_before=h_before,
            active_c_pages=st["active_c_pages"],
            active_h_pages=st["active_h_pages"],
            sentinel_c_pages=fix["sentinel_c_pages"],
            sentinel_h_pages=fix["sentinel_h_pages"],
            state_dtype=state_dtype,
        )
        step_reports.append(rep)
        if not rep.passed:
            errors.extend(f"{step_key}: {e}" for e in rep.errors)

    all_passed = (
        len(errors) == 0
        and step_reports[0].passed
        and step_reports[1].passed
        and (static_rep is None or static_rep.passed)
        and (formal_rep is None or formal_rep.passed)
    )
    return KdaVerificationReport(
        passed=all_passed,
        mode=mode,
        state_dtype=dtype_name(state_dtype),
        baseline_kind=baseline_kind,
        step1=step_reports[0],
        step2=step_reports[1],
        static_audit=static_rep,
        formal_frame=formal_rep,
        errors=errors,
    )
