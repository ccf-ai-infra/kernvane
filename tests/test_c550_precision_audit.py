# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests & CI registry gate for Kernvane precision audit diagnostics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from vllm_metax.diagnostics.precision_audit import (
    compute_tensor_diff,
    install_layer_hash_hooks,
    is_layer_hash_enabled,
    is_precision_audit_active,
    is_shadow_enabled,
    reload_audit_config,
    report_shadow_diff,
)
from vllm_metax.diagnostics.precision_registry import (
    PRECISION_POINTS,
    PRECISION_REGISTRY,
    VALID_RISK_LEVELS,
    all_registered_env_flags,
    build_manifest_records,
    format_precision_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_kernvane_tokens(text: str) -> set[str]:
    """Extract all ``KERNVANE_[A-Z0-9_]+`` identifiers without regex."""
    tokens: set[str] = set()
    prefix = "KERNVANE_"
    start = 0
    n = len(text)
    while True:
        idx = text.find(prefix, start)
        if idx < 0:
            break
        end = idx + len(prefix)
        while end < n and (
            text[end].isupper() or text[end].isdigit() or text[end] == "_"
        ):
            end += 1
        tok = text[idx:end].rstrip("_")
        if len(tok) > len(prefix):
            tokens.add(tok)
        start = end
    return tokens


def test_all_kernvane_env_flags_registered() -> None:
    """CI gate: every KERNVANE_* env flag in source must be registered."""
    registered = all_registered_env_flags()
    discovered: dict[str, list[str]] = {}
    for root_name in ("vllm_metax", "engine"):
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        for py_path in root.rglob("*.py"):
            if "__pycache__" in py_path.parts:
                continue
            text = py_path.read_text(encoding="utf-8", errors="ignore")
            for tok in _extract_kernvane_tokens(text):
                discovered.setdefault(tok, []).append(
                    str(py_path.relative_to(REPO_ROOT))
                )

    unregistered = sorted(set(discovered) - registered)
    assert not unregistered, (
        "Found unregistered KERNVANE_* flags! Add each to "
        "vllm_metax/diagnostics/precision_registry.py:\n"
        + "\n".join(
            f"  - {flag} (seen in {discovered[flag][0]})" for flag in unregistered
        )
    )


def test_registry_metadata_invariants() -> None:
    point_ids = [pt.point_id for pt in PRECISION_POINTS]
    assert len(point_ids) == len(set(point_ids)), "Duplicate point_id found"
    for pt in PRECISION_POINTS:
        assert pt.risk_level in VALID_RISK_LEVELS
        assert pt.env_flag.startswith("KERNVANE_")
        assert pt.fallback
        assert pt.summary


def test_master_switches_and_manifest_formatting() -> None:
    pt_q = PRECISION_REGISTRY["mla.int8_q_mma"]
    pt_kkt = PRECISION_REGISTRY["kda.fast_kkt"]
    pt_kv = PRECISION_REGISTRY["mla.int8_kv_656"]

    assert pt_q.is_effective_enabled({}) is True
    assert pt_q.is_effective_enabled({"KERNVANE_C550_FAST_DECODE_OPS": "0"}) is False
    assert pt_q.is_effective_enabled({"KERNVANE_SAGE21_FAST_DECODE_OPS": "0"}) is False
    assert pt_q.is_effective_enabled({"KERNVANE_C550_MLA_INT8_Q_MMA": "0"}) is False

    assert pt_kkt.is_effective_enabled({}) is True
    assert pt_kkt.is_effective_enabled({"KERNVANE_C550_FAST_PREFILL_OPS": "0"}) is False

    assert pt_kv.is_effective_enabled({}) is False
    assert pt_kv.is_effective_enabled({"KERNVANE_SAGE21_INT8_KV_656": "1"}) is True

    records = build_manifest_records({"KERNVANE_SAGE21_INT8_KV_656": "1"})
    assert any(r["point_id"] == "mla.int8_kv_656" and r["active"] for r in records)
    manifest = format_precision_manifest(
        {"KERNVANE_SAGE21_INT8_KV_656": "1"}, include_inactive=True
    )
    assert "[Kernvane Precision Manifest]" in manifest
    assert "mla.int8_kv_656" in manifest
    assert "inactive=" in manifest


def test_audit_config_parsing_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        reload_audit_config({})
        assert not is_precision_audit_active()
        assert not is_layer_hash_enabled()
        assert not is_shadow_enabled("mla.int8_q_mma")

        reload_audit_config(
            {
                "KERNVANE_PRECISION_AUDIT": "layer_hash,shadow:mla.int8_q_mma,kda.fast_kkt"
            }
        )
        assert is_precision_audit_active()
        assert is_layer_hash_enabled()
        assert is_shadow_enabled("mla.int8_q_mma")
        assert is_shadow_enabled("kda.fast_kkt")
        assert not is_shadow_enabled("moe.w8a8_w2_sdot4")

        reload_audit_config({"KERNVANE_PRECISION_AUDIT": "shadow:all"})
        assert is_shadow_enabled("moe.w8a8_w2_sdot4")
        assert is_shadow_enabled("mla.int8_kv_656")
    finally:
        reload_audit_config()


def test_shadow_diff_pass_violation_and_jsonl(tmp_path: Path) -> None:
    try:
        reload_audit_config(
            {
                "KERNVANE_PRECISION_AUDIT": "shadow:mla.int8_q_mma",
                "KERNVANE_PRECISION_AUDIT_DIR": str(tmp_path),
            }
        )
        ref = torch.randn(32, 64, dtype=torch.float32)
        good_fast = ref + 1e-4 * torch.randn_like(ref)
        rec_ok = report_shadow_diff("mla.int8_q_mma", good_fast, ref, rank=0)
        assert rec_ok["passed"] is True
        assert rec_ok["cos_sim"] > 0.9999

        bad_fast = ref.clone()
        bad_fast[0, 0] = float("nan")
        rec_bad = report_shadow_diff("mla.int8_q_mma", bad_fast, ref, rank=0)
        assert rec_bad["passed"] is False
        assert rec_bad["fast_nan"] == 1

        shadow_file = tmp_path / "shadow_rank0.jsonl"
        lines = [json.loads(ln) for ln in shadow_file.read_text().splitlines()]
        assert len(lines) == 2
        assert lines[0]["passed"] is True
        assert lines[1]["passed"] is False
    finally:
        reload_audit_config()


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int, perturb: float = 0.0, inject_nan: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(hidden))
        self.perturb = perturb
        self.inject_nan = inject_nan

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = hidden_states @ self.weight
        if self.perturb != 0.0:
            out = out * (1.0 + self.perturb)
        if self.inject_nan:
            out = out.clone()
            out[0, 0] = float("nan")
        return out, residual


class _ToyModel(nn.Module):
    def __init__(self, perturb_layer: int | None = None, inject_nan: bool = False):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [
                _ToyLayer(
                    16,
                    perturb=0.05 if i == perturb_layer else 0.0,
                    inject_nan=inject_nan and i == perturb_layer,
                )
                for i in range(4)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.zeros_like(x)
        for layer in self.model.layers:
            x, r = layer(x, r)
        return x


def test_load_hooks_share_one_patch_and_do_not_stack(monkeypatch):
    from types import SimpleNamespace

    from vllm_metax.patch.enhancement.static_eplb import static_eplb as hooks

    assert hooks.GPUModelRunner.load_model is hooks.load_model
    assert hooks.GPUModelRunnerV2.load_model is hooks.load_model_v2
    for name in (
        hooks.StaticEplbRecorder.IMPORT_ENV,
        hooks.StaticEplbRecorder.EXPORT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    model = _ToyModel()
    runner = SimpleNamespace(model=model, parallel_config=None)
    load = hooks._wrap_load_model(lambda self, **kwargs: self.model)
    try:
        reload_audit_config({"KERNVANE_PRECISION_AUDIT": "layer_hash"})
        assert load(runner, load_dummy_weights=True) is model
        assert all(not layer._forward_hooks for layer in model.model.layers)
        for _ in range(2):
            assert load(runner) is model
            assert all(len(layer._forward_hooks) == 1 for layer in model.model.layers)
        reload_audit_config({})
        load(runner)
        assert all(not layer._forward_hooks for layer in model.model.layers)
    finally:
        reload_audit_config()


def _load_diff_module():
    spec = importlib.util.spec_from_file_location(
        "diff_precision_trace", REPO_ROOT / "tools" / "diff_precision_trace.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_layer_hash_and_diff_cli_pinpoints_first_divergent_layer(
    tmp_path: Path,
) -> None:
    diff_mod = _load_diff_module()
    torch.manual_seed(0)
    x = torch.randn(4, 16)

    base_path = tmp_path / "base.jsonl"
    suspect_path = tmp_path / "suspect.jsonl"
    nan_path = tmp_path / "nan.jsonl"

    m_base = _ToyModel()
    h1 = install_layer_hash_hooks(m_base, output_path=base_path, rank=0)
    m_base(x)
    for h in h1:
        h.remove()

    m_bad = _ToyModel(perturb_layer=2)
    h2 = install_layer_hash_hooks(m_bad, output_path=suspect_path, rank=0)
    m_bad(x)
    for h in h2:
        h.remove()

    summary = diff_mod.compare_traces(
        diff_mod.load_trace(base_path),
        diff_mod.load_trace(suspect_path),
        rel_l2_tol=1e-3,
        max_abs_tol=1e-2,
    )
    assert summary["matched_points"] == 4
    assert summary["first_divergence"] is not None
    assert summary["first_divergence"]["layer"] == 2
    assert summary["first_divergence"]["step"] == 0
    assert (
        diff_mod.main([str(base_path), str(suspect_path), "--fail-on-divergence"]) == 1
    )

    m_nan = _ToyModel(perturb_layer=1, inject_nan=True)
    h3 = install_layer_hash_hooks(m_nan, output_path=nan_path, rank=0)
    m_nan(x)
    for h in h3:
        h.remove()

    nan_summary = diff_mod.compare_traces(
        diff_mod.load_trace(base_path),
        diff_mod.load_trace(nan_path),
    )
    assert nan_summary["first_divergence"] is not None
    assert nan_summary["first_divergence"]["layer"] == 1
    assert nan_summary["first_divergence"]["nan_inf_introduced"] is True


def test_compute_tensor_diff_zero_tensors() -> None:
    z = torch.zeros(8, 8)
    m = compute_tensor_diff(z, z)
    assert m["cos_sim"] == 1.0
    assert m["max_abs"] == 0.0
    assert m["rel_l2"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")
def test_c550_int8_kv_656_live_shadow_hook(tmp_path: Path) -> None:
    """Live GPU verification of the mla.int8_kv_656 shadow probe."""
    from vllm_metax.v1.attention.ops.mla_kv_int8_656 import (
        concat_and_cache_mla_int8_656,
    )

    try:
        reload_audit_config(
            {
                "KERNVANE_PRECISION_AUDIT": "shadow:mla.int8_kv_656",
                "KERNVANE_PRECISION_AUDIT_DIR": str(tmp_path),
            }
        )
        torch.manual_seed(42)
        num_tokens = 16
        kv_c = torch.randn(num_tokens, 512, device="cuda", dtype=torch.bfloat16)
        k_pe = torch.randn(num_tokens, 64, device="cuda", dtype=torch.bfloat16)
        kv_cache = torch.zeros(2, 64, 656, device="cuda", dtype=torch.uint8)
        slot_mapping = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

        concat_and_cache_mla_int8_656(kv_c, k_pe, kv_cache, slot_mapping)

        shadow_file = tmp_path / "shadow_rank0.jsonl"
        assert shadow_file.exists()
        recs = [json.loads(ln) for ln in shadow_file.read_text().splitlines()]
        assert len(recs) == 1
        assert recs[0]["point_id"] == "mla.int8_kv_656"
        assert recs[0]["passed"] is True
        assert recs[0]["cos_sim"] > 0.9999
    finally:
        reload_audit_config()
