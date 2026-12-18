# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Zero-overhead-when-off runtime precision audit: layer_hash + shadow probes.

Controlled solely by ``KERNVANE_PRECISION_AUDIT`` (comma-separated modes):

- unset / ``off`` / ``0``: completely disabled (single boolean fast-exit).
- ``manifest``: verbose startup manifest including inactive fast paths.
- ``layer_hash``: attach lightweight per-layer fingerprint hooks to loaded
  decoder layers and append JSONL stats (``l2_norm``, ``mean``, ``std``,
  ``max_abs``, ``nan_count``, ``inf_count``) to ``KERNVANE_PRECISION_AUDIT_DIR``.
- ``shadow:all`` or ``shadow:<point_id>[,<point_id>...]``: run the fallback
  reference path alongside selected high-risk fast paths and log/record
  ``cos_sim``, ``max_abs``, and ``rel_l2`` against the registry tolerances.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .precision_registry import PRECISION_REGISTRY

logger = logging.getLogger(__name__)

_AUDIT_ACTIVE: bool = False
_MANIFEST_VERBOSE: bool = False
_LAYER_HASH_ENABLED: bool = False
_SHADOW_ALL: bool = False
_SHADOW_POINTS: frozenset[str] = frozenset()
_AUDIT_DIR: Path | None = None
_MAX_STEPS: int = 0
_SHADOW_CALL_COUNTS: dict[str, int] = {}


def reload_audit_config(environ: Mapping[str, str] | None = None) -> None:
    """Parse ``KERNVANE_PRECISION_AUDIT*`` into module-level fast-path flags."""
    global _AUDIT_ACTIVE, _MANIFEST_VERBOSE, _LAYER_HASH_ENABLED
    global _SHADOW_ALL, _SHADOW_POINTS, _AUDIT_DIR, _MAX_STEPS

    env = os.environ if environ is None else environ
    raw = env.get("KERNVANE_PRECISION_AUDIT", "").strip()
    _MANIFEST_VERBOSE = False
    _LAYER_HASH_ENABLED = False
    _SHADOW_ALL = False
    shadow_pts: set[str] = set()

    if raw and raw.lower() not in ("0", "off", "false", "none"):
        # Support "layer_hash,shadow:mla.int8_q_mma+kda.fast_kkt" as well as
        # comma-separated point IDs after "shadow:".
        in_shadow_list = False
        for token in raw.split(","):
            tok = token.strip()
            if not tok:
                continue
            low = tok.lower()
            if low == "manifest":
                _MANIFEST_VERBOSE = True
                in_shadow_list = False
            elif low == "layer_hash":
                _LAYER_HASH_ENABLED = True
                in_shadow_list = False
            elif low.startswith("shadow:"):
                in_shadow_list = True
                spec = tok[len("shadow:") :].strip()
                for item in spec.split("+"):
                    item_s = item.strip()
                    if not item_s:
                        continue
                    if item_s.lower() == "all":
                        _SHADOW_ALL = True
                    else:
                        shadow_pts.add(item_s)
            elif in_shadow_list:
                if low == "all":
                    _SHADOW_ALL = True
                else:
                    shadow_pts.add(tok)

    _SHADOW_POINTS = frozenset(shadow_pts)
    _AUDIT_ACTIVE = (
        _MANIFEST_VERBOSE or _LAYER_HASH_ENABLED or _SHADOW_ALL or bool(_SHADOW_POINTS)
    )

    dir_raw = env.get("KERNVANE_PRECISION_AUDIT_DIR", "").strip()
    _AUDIT_DIR = Path(dir_raw) if dir_raw else None

    max_steps_raw = env.get("KERNVANE_PRECISION_AUDIT_MAX_STEPS", "0").strip()
    try:
        _MAX_STEPS = max(0, int(max_steps_raw))
    except ValueError:
        _MAX_STEPS = 0


reload_audit_config()


def _is_capturing_cuda_graph() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def is_precision_audit_active() -> bool:
    return _AUDIT_ACTIVE


def is_manifest_verbose_enabled() -> bool:
    return _MANIFEST_VERBOSE


def is_layer_hash_enabled() -> bool:
    return _LAYER_HASH_ENABLED


def is_shadow_enabled(point_id: str) -> bool:
    """Fast O(1) check used at hot kernel call sites (zero cost when off)."""
    if not _AUDIT_ACTIVE:
        return False
    if not (_SHADOW_ALL or point_id in _SHADOW_POINTS):
        return False
    return not _is_capturing_cuda_graph()


def _extract_primary_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    return None


def compute_tensor_fingerprint(tensor: torch.Tensor) -> dict[str, Any]:
    """Compute compact FP32 summary statistics for a single activation tensor."""
    with torch.no_grad():
        x = tensor.detach().float()
        nan_count = int(torch.isnan(x).sum().item())
        inf_count = int(torch.isinf(x).sum().item())
        if x.numel() == 0:
            return {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "numel": 0,
                "l2_norm": 0.0,
                "mean": 0.0,
                "std": 0.0,
                "max_abs": 0.0,
                "nan_count": nan_count,
                "inf_count": inf_count,
            }
        finite = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": int(x.numel()),
            "l2_norm": float(torch.linalg.vector_norm(finite).item()),
            "mean": float(finite.mean().item()),
            "std": float(finite.std(unbiased=False).item()),
            "max_abs": float(finite.abs().max().item()),
            "nan_count": nan_count,
            "inf_count": inf_count,
        }


def compute_tensor_diff(
    fast: torch.Tensor,
    ref: torch.Tensor,
) -> dict[str, float | int]:
    """Compare ``fast`` vs ``ref`` in FP32 and return error metrics."""
    with torch.no_grad():
        f = fast.detach().float().reshape(-1)
        r = ref.detach().float().reshape(-1)
        fast_nan = int(torch.isnan(f).sum().item())
        fast_inf = int(torch.isinf(f).sum().item())
        ref_nan = int(torch.isnan(r).sum().item())
        ref_inf = int(torch.isinf(r).sum().item())
        if f.numel() == 0:
            return {
                "numel": 0,
                "cos_sim": 1.0,
                "max_abs": 0.0,
                "rel_l2": 0.0,
                "fast_nan": fast_nan,
                "fast_inf": fast_inf,
                "ref_nan": ref_nan,
                "ref_inf": ref_inf,
            }
        diff = f - r
        max_abs = float(diff.abs().max().item())
        f_norm = float(torch.linalg.vector_norm(f).item())
        r_norm = float(torch.linalg.vector_norm(r).item())
        d_norm = float(torch.linalg.vector_norm(diff).item())
        if f_norm == 0.0 and r_norm == 0.0:
            cos_sim = 1.0
            rel_l2 = 0.0
        else:
            denom = max(f_norm * r_norm, 1e-12)
            cos_sim = float(torch.dot(f, r).item() / denom)
            rel_l2 = float(d_norm / max(r_norm, 1e-12))
        return {
            "numel": int(f.numel()),
            "cos_sim": cos_sim,
            "max_abs": max_abs,
            "rel_l2": rel_l2,
            "fast_nan": fast_nan,
            "fast_inf": fast_inf,
            "ref_nan": ref_nan,
            "ref_inf": ref_inf,
        }


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def report_shadow_diff(
    point_id: str,
    fast: torch.Tensor,
    ref: torch.Tensor,
    *,
    extra: dict[str, Any] | None = None,
    rank: int | None = None,
) -> dict[str, Any]:
    """Compare fast vs reference outputs, check registry tolerance, and log."""
    metrics = compute_tensor_diff(fast, ref)
    pt = PRECISION_REGISTRY.get(point_id)
    min_cos = pt.min_cos if pt is not None else None
    max_abs_tol = pt.max_abs_tol if pt is not None else None

    nan_inf_introduced = (metrics["fast_nan"] > metrics["ref_nan"]) or (
        metrics["fast_inf"] > metrics["ref_inf"]
    )
    cos_fail = min_cos is not None and float(metrics["cos_sim"]) < min_cos
    abs_fail = max_abs_tol is not None and float(metrics["max_abs"]) > max_abs_tol
    passed = not (nan_inf_introduced or cos_fail or abs_fail)

    call_idx = _SHADOW_CALL_COUNTS.get(point_id, 0)
    _SHADOW_CALL_COUNTS[point_id] = call_idx + 1

    eff_rank = (
        int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")) or "0")
        if rank is None
        else rank
    )
    record: dict[str, Any] = {
        "kind": "shadow",
        "point_id": point_id,
        "call_idx": call_idx,
        "rank": eff_rank,
        "passed": passed,
        "min_cos": min_cos,
        "max_abs_tol": max_abs_tol,
        "shape": list(fast.shape),
        "dtype": str(fast.dtype),
        **metrics,
    }
    if extra:
        record["extra"] = extra

    msg = (
        f"[Kernvane Precision Shadow] point={point_id} call={call_idx} "
        f"passed={passed} cos={metrics['cos_sim']:.6f} "
        f"max_abs={metrics['max_abs']:.6g} rel_l2={metrics['rel_l2']:.6g} "
        f"nan={metrics['fast_nan']}/{metrics['ref_nan']} "
        f"shape={list(fast.shape)}"
    )
    if extra:
        msg += f" extra={extra}"
    if not passed:
        logger.warning("PRECISION SHADOW VIOLATION: %s", msg)
    else:
        logger.info("%s", msg)

    if _AUDIT_DIR is not None:
        _append_jsonl(_AUDIT_DIR / f"shadow_rank{eff_rank}.jsonl", record)
    return record


def record_layer_fingerprint(
    output_path: Path,
    *,
    step: int,
    layer: int,
    stage: str,
    tensor: torch.Tensor,
    rank: int = 0,
) -> dict[str, Any]:
    """Compute and append a single layer fingerprint record to ``output_path``."""
    record = {
        "kind": "layer_hash",
        "rank": rank,
        "step": step,
        "layer": layer,
        "stage": stage,
        **compute_tensor_fingerprint(tensor),
    }
    _append_jsonl(output_path, record)
    return record


def _discover_decoder_layers(model: nn.Module) -> nn.ModuleList | None:
    """Locate the primary decoder ``nn.ModuleList`` across vLLM model layouts."""
    candidate_paths = (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("layers",),
    )
    for path in candidate_paths:
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur

    for name, module in model.named_modules():
        if (
            name.endswith(".layers")
            and isinstance(module, nn.ModuleList)
            and len(module) > 0
        ):
            return module
    return None


def install_layer_hash_hooks(
    model: nn.Module,
    *,
    output_path: Path | None = None,
    rank: int = 0,
    max_steps: int | None = None,
) -> list[Any]:
    """Attach lightweight forward hooks to decoder layers to dump fingerprints.

    Safe under CUDA Graph capture: hooks are skipped while
    ``torch.cuda.is_current_stream_capturing()`` is True.
    """
    layers = _discover_decoder_layers(model)
    if layers is None:
        logger.warning(
            "[Kernvane Precision Audit] layer_hash could not locate decoder "
            "layers on %s; no hooks installed.",
            type(model).__name__,
        )
        return []

    target_dir = _AUDIT_DIR or Path("/tmp/kernvane_precision_audit")
    out_file = (
        output_path
        if output_path is not None
        else target_dir / f"layer_hash_rank{rank}.jsonl"
    )
    step_cap = _MAX_STEPS if max_steps is None else max_steps
    layer_steps: dict[int, int] = {}
    handles: list[Any] = []

    for idx, layer_mod in enumerate(layers):

        def _make_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                if _is_capturing_cuda_graph():
                    return
                step = layer_steps.get(layer_idx, 0)
                if step_cap > 0 and step >= step_cap:
                    return
                tensor = _extract_primary_tensor(out)
                if tensor is None:
                    return
                layer_steps[layer_idx] = step + 1
                record_layer_fingerprint(
                    out_file,
                    step=step,
                    layer=layer_idx,
                    stage="layer_out",
                    tensor=tensor,
                    rank=rank,
                )

            return _hook

        handles.append(layer_mod.register_forward_hook(_make_hook(idx)))

    logger.info(
        "[Kernvane Precision Audit] Installed layer_hash hooks on %d layers "
        "(rank=%d, out=%s, max_steps=%d).",
        len(handles),
        rank,
        out_file,
        step_cap,
    )
    return handles


def refresh_layer_hash_hooks(runner: Any) -> None:
    """Attach layer_hash hooks after model load; never stack after reload."""
    for handle in getattr(runner, "_kernvane_layer_hash_handles", ()):
        handle.remove()
    runner._kernvane_layer_hash_handles = []
    if not is_layer_hash_enabled():
        return
    model = getattr(runner, "model", None)
    if model is not None:
        rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")) or "0")
        runner._kernvane_layer_hash_handles = install_layer_hash_hooks(model, rank=rank)
