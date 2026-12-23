# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unified L1 -> L2 -> L3 State-Compression & Hybrid Alignment Autotuner.

Portable across model families (MLA, Sparse-MLA, GQA, Hybrid KDA/GDN) and
hardware generations via three orthogonal boundaries:
  1. ModelSignature   (extracted automatically from config.json)
  2. HardwareCaps     (probed from runtime/arch.py)
  3. StateFormatPlugin Registry (each native backend registers its ABI + L2 bench)

Strict/lossless gate reduced precision on supplied calibration data, not
per-plugin priors. Cosine thresholds are not guarantees of bitwise identity.
Max-cap is an explicit exploratory mode; all L3 results are estimates.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kernvane_kernels.runtime.jit import cache_dir

STATE_POLICY_SCHEMA_VERSION = 2

QUALITY_TIER_MIN_COS: dict[str, float] = {
    "strict": 0.9990,
    "lossless": 0.9960,
    "max-cap": 0.9900,
}


@dataclass(frozen=True)
class HardwareCaps:
    arch: str
    wave_size: int
    num_cus: int
    hbm_gb: float
    hbm_bw_gbps: float
    native_mma_dtypes: tuple[str, ...]

    @classmethod
    def detect(cls) -> HardwareCaps:
        try:
            import torch

            from kernvane_kernels.runtime.arch import get_arch_info

            if torch.cuda.is_available():
                info = get_arch_info(torch.device("cuda:0"))
                props = torch.cuda.get_device_properties(0)
                return cls(
                    arch=info.family,
                    wave_size=info.wave_size,
                    num_cus=info.num_sms,
                    hbm_gb=round(props.total_memory / (1024**3), 1),
                    hbm_bw_gbps=1500.0 if info.is_xcore1000 else 1000.0,
                    native_mma_dtypes=("int8", "bf16", "fp16"),
                )
        except Exception:
            pass
        # An offline dry-run is not evidence that MetaX kernels are available.
        return cls("unknown", 0, 0, 0.0, 1000.0, ())


@dataclass(frozen=True)
class ModelSignature:
    model_name: str
    attn_family: str  # "gqa" | "mla" | "sparse_mla"
    num_attn_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    kv_lora_rank: int
    has_rope_in_kv: bool
    max_model_len: int
    linear_family: str | None = None  # "kda" | "gdn" | None
    num_linear_layers: int = 0
    linear_num_v_heads: int = 0
    linear_d_k: int = 0
    linear_d_v: int = 0
    has_indexer: bool = False
    index_head_dim: int = 0
    index_kpool: int = 1
    index_topk: int = 0
    config_digest: str = ""

    @property
    def shape_key(self) -> str:
        if "mla" in self.attn_family:
            return (
                f"{self.attn_family}_Hq{self.num_q_heads}"
                f"_L{self.kv_lora_rank}_top{self.index_topk}"
            )
        return f"gqa_Hq{self.num_q_heads}_Hkv{self.num_kv_heads}_D{self.head_dim}"

    @classmethod
    def from_config_dict(cls, model_name: str, cfg: dict[str, Any]) -> ModelSignature:
        digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        tc = cfg.get("text_config", cfg)
        layer_types = tc.get("layer_types") or []
        n_total = int(tc["num_hidden_layers"])
        if layer_types:
            n_lin = sum(1 for x in layer_types if x == "linear_attention")
        elif int(tc.get("full_attention_interval", 0)) > 1 and (
            int(tc.get("linear_num_value_heads", 0)) > 0
            or bool(tc.get("linear_attn_config"))
        ):
            interval = int(tc["full_attention_interval"])
            n_lin = n_total - (n_total // interval)
        else:
            n_lin = 0
        n_attn = n_total - n_lin

        if "kv_lora_rank" in tc:
            has_idx = "index_head_dim" in tc
            attn_family = "sparse_mla" if has_idx else "mla"
            lcfg = tc.get("linear_attn_config") or {}
            lin_fam = "kda" if (n_lin > 0 and lcfg) else ("gdn" if n_lin > 0 else None)
            return cls(
                model_name=model_name,
                config_digest=digest,
                attn_family=attn_family,
                num_attn_layers=n_attn,
                num_q_heads=int(tc["num_attention_heads"]),
                num_kv_heads=1,
                head_dim=int(tc["kv_lora_rank"]),
                kv_lora_rank=int(tc["kv_lora_rank"]),
                has_rope_in_kv=int(tc.get("qk_rope_head_dim", 0)) > 0,
                max_model_len=int(tc.get("max_position_embeddings", 131072)),
                linear_family=lin_fam,
                num_linear_layers=n_lin,
                linear_num_v_heads=int(lcfg.get("num_heads", 0)),
                linear_d_k=int(lcfg.get("head_dim", 0)),
                linear_d_v=int(lcfg.get("head_dim", 0)),
                has_indexer=has_idx,
                index_head_dim=int(tc.get("index_head_dim", 0)),
                index_kpool=int(tc.get("index_kpool", 1)),
                index_topk=int(tc.get("index_topk", 0)),
            )

        has_idx = "indexer_head_dim" in tc
        return cls(
            model_name=model_name,
            config_digest=digest,
            attn_family="gqa",
            num_attn_layers=n_attn,
            num_q_heads=int(tc["num_attention_heads"]),
            num_kv_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            kv_lora_rank=0,
            has_rope_in_kv=True,
            max_model_len=int(tc.get("max_position_embeddings", 40960)),
            linear_family="gdn" if n_lin > 0 else None,
            num_linear_layers=n_lin,
            linear_num_v_heads=int(tc.get("linear_num_value_heads", 0)),
            linear_d_k=int(tc.get("linear_key_head_dim", 0)),
            linear_d_v=int(tc.get("linear_value_head_dim", 0)),
            has_indexer=has_idx,
            index_head_dim=int(tc.get("indexer_head_dim", 0)),
            index_kpool=int(tc.get("indexer_compress_ratio", 1)),
            index_topk=int(tc.get("indexer_budget", 0)),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> ModelSignature:
        p = Path(model_dir)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        return cls.from_config_dict(p.name, cfg)


@dataclass(frozen=True)
class WorkloadEnvelope:
    tp_size: int = 1
    avail_kv_gib_per_rank: float = 32.0
    concurrency: int = 16
    avg_ctx_len: int = 32768
    turns: int = 2
    out_tokens_per_turn: int = 256

    def __post_init__(self) -> None:
        if any(
            type(x) is not int or x <= 0
            for x in (
                self.tp_size,
                self.concurrency,
                self.avg_ctx_len,
                self.turns,
                self.out_tokens_per_turn,
            )
        ) or (
            not math.isfinite(self.avail_kv_gib_per_rank)
            or self.avail_kv_gib_per_rank <= 0
        ):
            raise ValueError(
                "State tuning needs positive TP, memory and workload dimensions"
            )


@dataclass(frozen=True)
class StateFormatPlugin:
    name: str
    attn_families: tuple[str, ...]
    supported_arches: tuple[str, ...]
    bytes_per_head_tok_fn: Callable[[ModelSignature], int]
    env_flags: dict[str, str]
    cli_flags: tuple[str, ...] = ()
    supported_head_dims: tuple[int, ...] = ()
    default_l1_cos: float = 0.995
    shield_overhead_frac: float = 0.0
    requires_block_size: int | None = None
    analytical_eff_bw_frac: float = 0.65
    analytical_floor_us: float = 35.0
    bench_us_fn: Callable[[int, int, ModelSignature, int], float] | None = None


def _bench_mx_mla(group_size: int) -> Callable[[int, int, ModelSignature, int], float]:
    def _run(B: int, L: int, sig: ModelSignature, tp: int) -> float:
        import torch

        from kernvane_kernels.ops.mx_mla_int4 import (
            mx_mla_int4_sparse_decode,
            mx_mla_row_bytes,
        )

        dev = torch.device("cuda:0")
        H = max(1, sig.num_q_heads // tp)
        topk = sig.index_topk or 2048
        valid = min(L, topk)
        rb = mx_mla_row_bytes(group_size)
        num_slots = 65536
        kv = torch.randint(0, 127, (num_slots, rb), dtype=torch.uint8, device=dev)
        kv[:, 256:].view(torch.int16).fill_(0x3C00)
        q = torch.randn((B, H, 512), dtype=torch.bfloat16, device=dev)
        idx = torch.full((B, topk), -1, dtype=torch.int32, device=dev)
        idx[:, :valid] = torch.randint(
            0, num_slots, (B, valid), dtype=torch.int32, device=dev
        )
        out = torch.empty((B, H, 512), dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            mx_mla_int4_sparse_decode(
                q, kv, idx, 512**-0.5, out=out, group_size=group_size
            )
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(25):
            mx_mla_int4_sparse_decode(
                q, kv, idx, 512**-0.5, out=out, group_size=group_size
            )
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000.0 / 25

    return _run


def _bench_mx_gqa_k8v4(
    use_shield: bool,
) -> Callable[[int, int, ModelSignature, int], float]:
    def _run(B: int, L: int, sig: ModelSignature, tp: int) -> float:
        import torch

        from kernvane_kernels.ops.mx_gqa_k8v4 import (
            choose_gqa_num_splits,
            mx_gqa_k8v4_paged_decode,
            mx_gqa_k8v4_slot_bytes,
        )

        dev = torch.device("cuda:0")
        H_q = max(1, sig.num_q_heads // tp)
        H_kv = max(1, sig.num_kv_heads // tp)
        D = sig.head_dim
        bs = 16
        blks_per_req = max(1, (L + bs - 1) // bs)
        num_blks = B * blks_per_req
        sb = mx_gqa_k8v4_slot_bytes(D)
        kv = torch.randint(
            0, 127, (num_blks, bs, H_kv, sb), dtype=torch.uint8, device=dev
        )
        kv[..., D + D // 2 :].view(torch.int16).fill_(0x3C00)
        q = torch.randn((B, H_q, D), dtype=torch.bfloat16, device=dev)
        bt = torch.arange(num_blks, dtype=torch.int32, device=dev).view(B, blks_per_req)
        sl = torch.full((B,), L, dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        ns = choose_gqa_num_splits(B, H_q, H_kv, D)
        po = (
            torch.empty((B, H_q, ns, D), dtype=torch.float32, device=dev)
            if ns > 1
            else None
        )
        plse = (
            torch.empty((B, H_q, ns), dtype=torch.float32, device=dev)
            if ns > 1
            else None
        )
        blk_map = vs_pool = None
        if use_shield:
            blk_map = torch.full((num_blks,), -1, dtype=torch.int32, device=dev)
            n_sh = min(20, blks_per_req)
            vs_pool = torch.randn(
                (B * n_sh, bs, H_kv, D), dtype=torch.bfloat16, device=dev
            )
            cur = 0
            for b in range(B):
                chosen = list(range(min(4, blks_per_req)))
                tail_s = max(len(chosen), blks_per_req - (n_sh - len(chosen)))
                chosen.extend(range(tail_s, blks_per_req))
                for lb in chosen:
                    blk_map[b * blks_per_req + lb] = cur
                    cur += 1
        for _ in range(5):
            mx_gqa_k8v4_paged_decode(
                q,
                kv,
                bt,
                sl,
                D**-0.5,
                out=out,
                blk_to_vshield=blk_map,
                vshield_pool=vs_pool,
                num_splits=ns,
                partial_o=po,
                partial_lse=plse,
            )
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(25):
            mx_gqa_k8v4_paged_decode(
                q,
                kv,
                bt,
                sl,
                D**-0.5,
                out=out,
                blk_to_vshield=blk_map,
                vshield_pool=vs_pool,
                num_splits=ns,
                partial_o=po,
                partial_lse=plse,
            )
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000.0 / 25

    return _run


STATE_PLUGIN_REGISTRY: tuple[StateFormatPlugin, ...] = (
    StateFormatPlugin(
        name="MLA-656B-INT8",
        attn_families=("mla", "sparse_mla"),
        supported_arches=("xcore1000",),
        bytes_per_head_tok_fn=lambda s: 656,
        env_flags={
            "KERNVANE_SAGE21_INT8_KV_656": "1",
            "KERNVANE_SAGE21_MX_MLA_INT4": "0",
        },
        cli_flags=("--kv-cache-dtype", "fp8_ds_mla"),
        default_l1_cos=0.9999,
        requires_block_size=256,
        analytical_eff_bw_frac=0.22,
        analytical_floor_us=140.0,
    ),
    StateFormatPlugin(
        name="MX-MLA-320",
        attn_families=("mla", "sparse_mla"),
        supported_arches=("xcore1000",),
        bytes_per_head_tok_fn=lambda s: 320,
        env_flags={
            "KERNVANE_SAGE21_INT8_KV_656": "1",
            "KERNVANE_SAGE21_MX_MLA_INT4": "320",
        },
        cli_flags=("--kv-cache-dtype", "fp8_ds_mla"),
        default_l1_cos=0.9968,
        requires_block_size=256,
        bench_us_fn=_bench_mx_mla(16),
    ),
    StateFormatPlugin(
        name="MX-MLA-288",
        attn_families=("mla", "sparse_mla"),
        supported_arches=("xcore1000",),
        bytes_per_head_tok_fn=lambda s: 288,
        env_flags={
            "KERNVANE_SAGE21_INT8_KV_656": "1",
            "KERNVANE_SAGE21_MX_MLA_INT4": "1",
        },
        cli_flags=("--kv-cache-dtype", "fp8_ds_mla"),
        default_l1_cos=0.9940,
        requires_block_size=256,
        bench_us_fn=_bench_mx_mla(32),
    ),
    StateFormatPlugin(
        name="GQA-BF16",
        attn_families=("gqa",),
        supported_arches=("xcore1000", "any"),
        bytes_per_head_tok_fn=lambda s: 4 * s.head_dim,
        env_flags={"KERNVANE_MX_GQA_K8V4": "0", "KERNVANE_MX_GQA_SHIELD": "0"},
        default_l1_cos=1.0000,
    ),
    StateFormatPlugin(
        name="MX-GQA-K8V4-SHIELD",
        attn_families=("gqa",),
        supported_arches=("xcore1000",),
        bytes_per_head_tok_fn=lambda s: (13 * s.head_dim) // 8,
        env_flags={"KERNVANE_MX_GQA_K8V4": "1", "KERNVANE_MX_GQA_SHIELD": "1"},
        supported_head_dims=(128, 256),
        default_l1_cos=0.9977,
        shield_overhead_frac=0.015,
        bench_us_fn=_bench_mx_gqa_k8v4(True),
    ),
    StateFormatPlugin(
        name="MX-GQA-K8V4",
        attn_families=("gqa",),
        supported_arches=("xcore1000",),
        bytes_per_head_tok_fn=lambda s: (13 * s.head_dim) // 8,
        env_flags={"KERNVANE_MX_GQA_K8V4": "1", "KERNVANE_MX_GQA_SHIELD": "0"},
        supported_head_dims=(128, 256),
        default_l1_cos=0.9916,
        bench_us_fn=_bench_mx_gqa_k8v4(False),
    ),
)


def solve_hybrid_alignment(
    sig: ModelSignature,
    attn_bytes_per_tok_layer: int,
    tp_size: int,
    avail_gib: float,
    *,
    linear_state_dtype: str = "float32",
    fixed_block_size: int | None = None,
    shield_overhead_frac: float = 0.0,
) -> dict[str, Any]:
    """Model vLLM v1 hybrid attention/mamba page alignment & HBM KV token capacity."""
    eff_avail = int(avail_gib * (1.0 - shield_overhead_frac) * (1024**3))
    if sig.num_linear_layers == 0:
        bs = fixed_block_size or 16
        bpt_total = sig.num_attn_layers * attn_bytes_per_tok_layer
        return {
            "block_size": bs,
            "eff_attn_block_size": bs,
            "mamba_pad_pct": 0.0,
            "max_kv_tokens": int(eff_avail // max(1, bpt_total)),
            "linear_state_dtype": "none",
        }

    elem_b = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1}.get(
        linear_state_dtype, 4
    )
    lin_h = max(1, sig.linear_num_v_heads // tp_size)
    lin_state_bytes = lin_h * sig.linear_d_k * sig.linear_d_v * elem_b + 24576
    candidates = (fixed_block_size,) if fixed_block_size else (16, 32, 64, 128, 256)

    best: dict[str, Any] | None = None
    for bs in candidates:
        per_bs_attn = bs * attn_bytes_per_tok_layer
        mult = max(1, math.ceil(lin_state_bytes / per_bs_attn))
        eff_bs = bs * mult
        unified_pg = eff_bs * attn_bytes_per_tok_layer
        pad_pct = 100.0 * (unified_pg - lin_state_bytes) / max(1, lin_state_bytes)
        total_pages = eff_avail // max(1, unified_pg)
        lin_pages_reserved = 64 * sig.num_linear_layers
        attn_pages = max(0, total_pages - lin_pages_reserved)
        max_tokens = (attn_pages // max(1, sig.num_attn_layers)) * eff_bs
        rec = {
            "block_size": bs,
            "eff_attn_block_size": eff_bs,
            "mamba_pad_pct": round(pad_pct, 2),
            "unified_page_kib": round(unified_pg / 1024, 1),
            "max_kv_tokens": int(max_tokens),
            "linear_state_dtype": linear_state_dtype,
        }
        if best is None or rec["max_kv_tokens"] > best["max_kv_tokens"]:
            best = rec
    assert best is not None
    return best


def policy_key(
    sig: ModelSignature, hw: HardwareCaps, workload: WorkloadEnvelope, tier: str
) -> str:
    payload = [
        STATE_POLICY_SCHEMA_VERSION,
        asdict(sig),
        asdict(hw),
        asdict(workload),
        tier,
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _validated_scores(
    values: dict[str, float], *, latency: bool = False
) -> dict[str, float]:
    if not isinstance(values, dict) or any(
        not isinstance(k, str)
        or type(v) not in (int, float)
        or not math.isfinite(v)
        or (v <= 0 if latency else not -1 <= v <= 1)
        for k, v in values.items()
    ):
        raise ValueError("Invalid state calibration data")
    return dict(values)


def recommend_state_config(
    sig: ModelSignature,
    hw: HardwareCaps,
    workload: WorkloadEnvelope,
    *,
    quality_tier: str = "lossless",
    run_l2_bench: bool = False,
    l1_overrides: dict[str, float] | None = None,
    l2_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run L1 gate + L2 tactic lookup/bench + L3 memory-wall solver."""
    if quality_tier not in QUALITY_TIER_MIN_COS:
        raise ValueError(
            f"Unsupported quality_tier={quality_tier!r}; "
            f"choose from {tuple(QUALITY_TIER_MIN_COS)}"
        )
    min_cos = QUALITY_TIER_MIN_COS[quality_tier]
    l1_scores = _validated_scores({} if l1_overrides is None else l1_overrides)
    timings = _validated_scores(
        {} if l2_overrides is None else l2_overrides, latency=True
    )
    if (
        sig.num_attn_layers <= 0
        or sig.num_q_heads <= 0
        or sig.num_kv_heads <= 0
        or sig.head_dim <= 0
    ):
        raise ValueError("Invalid attention geometry")
    if run_l2_bench and hw.arch != "xcore1000":
        raise ValueError("Native L2 benchmarks require a supported MetaX device")

    ranked: list[dict[str, Any]] = []
    for plugin in STATE_PLUGIN_REGISTRY:
        if sig.attn_family not in plugin.attn_families:
            continue
        if (
            hw.arch not in plugin.supported_arches
            and "any" not in plugin.supported_arches
        ):
            continue
        if (
            plugin.supported_head_dims
            and sig.head_dim not in plugin.supported_head_dims
        ):
            continue
        if "mla" in sig.attn_family and (
            sig.kv_lora_rank != 512
            or (
                plugin.name.startswith("MX-MLA")
                and (sig.has_rope_in_kv or not sig.has_indexer)
            )
        ):
            continue
        if sig.num_q_heads % workload.tp_size or (
            sig.num_kv_heads % workload.tp_size and workload.tp_size % sig.num_kv_heads
        ):
            continue

        h_kv_rank = (
            1
            if "mla" in sig.attn_family
            else max(1, sig.num_kv_heads // workload.tp_size)
        )
        bpt_layer = h_kv_rank * plugin.bytes_per_head_tok_fn(sig)

        # For hybrid models, 16-bit linear state cuts recurrent HBM & page padding 2x:
        # KDA recurrent kernels accept bfloat16/float32; GDN accepts float16/float32.
        if sig.num_linear_layers == 0:
            lin_candidates: tuple[str, ...] = ("none",)
        elif sig.linear_family == "kda":
            lin_candidates = ("bfloat16", "float32")
        else:
            lin_candidates = ("float16", "float32")
        for lin_dt in lin_candidates:
            # Never transfer KV-only accuracy to a different recurrent state.
            key = plugin.name if lin_dt == "none" else f"{plugin.name}:{lin_dt}"
            baseline = plugin.name == "GQA-BF16" and lin_dt in ("none", "float32")
            if baseline:
                cos, source = 1.0, "reference"
            elif key in l1_scores:
                cos, source = l1_scores[key], "calibration"
            elif quality_tier == "max-cap":
                cos, source = plugin.default_l1_cos, "prior"
            else:
                ranked.append(
                    {
                        "plugin": plugin.name,
                        "linear_state_dtype": lin_dt,
                        "status": "NEEDS_CALIBRATION",
                        "calibration_key": key,
                    }
                )
                continue
            if cos < min_cos:
                ranked.append(
                    {
                        "plugin": plugin.name,
                        "linear_state_dtype": lin_dt,
                        "status": "REJECTED_L1",
                        "l1_cos": cos,
                        "l1_source": source,
                    }
                )
                continue
            align = solve_hybrid_alignment(
                sig,
                bpt_layer,
                workload.tp_size,
                workload.avail_kv_gib_per_rank,
                linear_state_dtype=lin_dt,
                fixed_block_size=plugin.requires_block_size,
                shield_overhead_frac=plugin.shield_overhead_frac,
            )

            # L2 decode step latency
            if not align["max_kv_tokens"]:
                ranked.append(
                    {"plugin": plugin.name, "status": "INSUFFICIENT_CAPACITY"}
                )
                continue
            if (
                run_l2_bench
                and plugin.bench_us_fn is not None
                and plugin.name not in timings
            ):
                timings[plugin.name] = plugin.bench_us_fn(
                    min(workload.concurrency, 16),
                    min(workload.avg_ctx_len, 16384),
                    sig,
                    workload.tp_size,
                )
                _validated_scores(timings, latency=True)
            if plugin.name in timings and plugin.bench_us_fn is not None:
                step_us = timings[plugin.name]
            else:
                eff_l = min(
                    workload.avg_ctx_len, sig.index_topk or workload.avg_ctx_len
                )
                read_bytes = workload.concurrency * eff_l * bpt_layer
                step_us = max(
                    plugin.analytical_floor_us,
                    read_bytes / (hw.hbm_bw_gbps * plugin.analytical_eff_bw_frac * 1e3),
                )

            active_kv = workload.concurrency * workload.avg_ctx_len
            max_kv = max(1, align["max_kv_tokens"])
            if active_kv <= max_kv * 0.95:
                pfx_hit = 0.99
            else:
                pfx_hit = max(0.0, 1.0 - (active_kv - max_kv * 0.5) / active_kv) * 0.15

            prefill_tps = (
                11500.0 * (workload.tp_size / 8.0)
                if "mla" in sig.attn_family
                else 6800.0 * workload.tp_size
            )
            t1_pref = active_kv / prefill_tps
            t2_pref = (
                active_kv * (1.0 - pfx_hit) + workload.concurrency * 200
            ) / prefill_tps
            decode_step_ms = (sig.num_attn_layers * step_us / 1000.0) + (
                20.0 if "mla" in sig.attn_family else 14.0
            )
            decode_turn = workload.out_tokens_per_turn * decode_step_ms / 1000.0
            est_wall = (t1_pref + decode_turn) + max(0, workload.turns - 1) * (
                t2_pref + decode_turn
            )

            cli = list(plugin.cli_flags)
            if align["block_size"] and "--block-size" not in cli:
                cli.extend(["--block-size", str(align["block_size"])])
            if lin_dt in ("float16", "bfloat16", "float32"):
                cli.extend(["--mamba-ssm-cache-dtype", lin_dt])

            ranked.append(
                {
                    "plugin": plugin.name,
                    "linear_state_dtype": lin_dt,
                    "status": "PASS",
                    "l1_cos": cos,
                    "l1_source": source,
                    "l2_source": "microbenchmark"
                    if plugin.name in timings and plugin.bench_us_fn is not None
                    else "estimate",
                    "l3_source": "estimate",
                    "block_size": align["block_size"],
                    "mamba_pad_pct": align["mamba_pad_pct"],
                    "max_kv_tokens": align["max_kv_tokens"],
                    "pfx_hit_est": round(pfx_hit * 100, 1),
                    "attn_us_per_layer": round(step_us, 1),
                    "est_wall_s": round(est_wall, 2),
                    "env_flags": dict(plugin.env_flags),
                    "cli_flags": cli,
                }
            )

    ranked.sort(
        key=lambda r: (r.get("est_wall_s", math.inf), -r.get("max_kv_tokens", 0))
    )
    best = next((r for r in ranked if r["status"] == "PASS"), None)
    return {
        "schema_version": STATE_POLICY_SCHEMA_VERSION,
        "arch": hw.arch,
        "policy_key": policy_key(sig, hw, workload, quality_tier),
        "l1_scores": l1_scores,
        "l2_us": timings,
        "quality_tier": quality_tier,
        "model": asdict(sig),
        "workload": asdict(workload),
        "recommended": best,
        "candidates": ranked,
    }


def default_state_policy_path(arch: str, model_name: str, key: str) -> Path:
    safe_arch = "".join(c for c in arch if c.isalnum()) or "unknown"
    safe_model = "".join(c if c.isalnum() or c in "-_." else "_" for c in model_name)
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid policy key")
    return cache_dir() / f"state_policy_{safe_arch}_{safe_model[:48]}_{key}.json"


def load_or_recommend(
    sig: ModelSignature, hw: HardwareCaps, workload: WorkloadEnvelope, tier: str
) -> dict[str, Any]:
    """Reuse only matching observations. Rebuild all launch flags from the registry."""
    key = policy_key(sig, hw, workload, tier)
    path = default_state_policy_path(hw.arch, sig.model_name, key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            isinstance(data, dict)
            and data.get("schema_version") == STATE_POLICY_SCHEMA_VERSION
            and data.get("policy_key") == key
            and data.get("quality_tier") == tier
            and data.get("model") == asdict(sig)
            and data.get("arch") == hw.arch
            and data.get("workload") == asdict(workload)
        ):
            return recommend_state_config(
                sig,
                hw,
                workload,
                quality_tier=tier,
                l1_overrides=_validated_scores(data.get("l1_scores", {})),
                l2_overrides=_validated_scores(data.get("l2_us", {}), latency=True),
            )
    except (OSError, ValueError, OverflowError):
        pass
    return recommend_state_config(sig, hw, workload, quality_tier=tier)


def save_state_policy(report: dict[str, Any], output: Path | None = None) -> Path:
    dest = output or default_state_policy_path(
        report["arch"], report["model"]["model_name"], report["policy_key"]
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", dir=dest.parent, delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(payload)
    Path(tmp.name).replace(dest)
    return dest
