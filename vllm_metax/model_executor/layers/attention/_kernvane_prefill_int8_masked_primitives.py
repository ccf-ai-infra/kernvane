# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""NoPE pilot: compact selected physical slots before BF16 Masked MHA."""

from collections.abc import Callable
import json
import math
import os
from statistics import median
from time import perf_counter

import torch
from vllm.triton_utils import tl, triton

PAGE = 64
LATENT = 512
SLOT_BYTES = 656
HEADS = 16
HEAD_DIM = 256
PADDED_HEADS = 64
TOPK_POOLS = 512
TOPK_WIDTH = 2176
CTX = 32768
QUERY_TILE = 128
MAX_SELECTED_PER_TILE = 8192
NRMS_LIMIT = 0.008
MAX_REL_LIMIT = 0.025


@triton.jit
def _gather_selected_int8(
    CACHE,
    SLOT,
    OUTPUT,
    BLOCK_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
):
    i = tl.program_id(0)
    s = tl.load(SLOT + i).to(tl.int64)
    valid = (s >= 0) & (s < CACHE_ROWS)
    s = tl.where(valid, s, 0)
    base = CACHE + (s // BLOCK_SIZE) * BLOCK_STRIDE + (s % BLOCK_SIZE) * ROW_STRIDE
    offs = tl.arange(0, 128)
    scale_ptr = (base + 512).to(tl.pointer_type(tl.float32))
    for g in tl.static_range(4):
        q = tl.load(base + g * 128 + offs, mask=valid, other=0).to(tl.float32)
        scale = tl.load(scale_ptr + g, mask=valid, other=0.0)
        tl.store(OUTPUT + i.to(tl.int64) * 512 + g * 128 + offs, q * scale)


def gather_selected(cache, slots):
    if (
        cache.ndim != 3
        or cache.shape[2] != SLOT_BYTES
        or cache.dtype != torch.int8
        or cache.stride(-1) != 1
        or slots.ndim != 1
        or slots.dtype != torch.int32
        or not slots.is_contiguous()
        or slots.device != cache.device
    ):
        raise ValueError(
            "requires signed INT8 656B cache and contiguous physical slots"
        )
    page = cache.shape[1]
    out = torch.empty(
        (slots.numel(), LATENT), device=cache.device, dtype=torch.bfloat16
    )
    if slots.numel():
        _gather_selected_int8[(slots.numel(),)](
            cache,
            slots,
            out,
            cache.stride(0),
            cache.stride(1),
            page,
            cache.shape[0] * page,
            num_warps=4,
        )
    return out


def compact_references(refs, nslots):
    """Return unique physical slots and row-local remap, retaining -1 padding."""
    if refs.ndim != 2 or refs.dtype != torch.int32 or nslots <= 0:
        raise ValueError("invalid sparse reference layout")
    safe = torch.where((refs >= 0) & (refs < nslots), refs, -1)
    flat = torch.cat((safe.flatten(), safe.new_full((1,), -1)))
    selected, inverse = torch.unique(flat, sorted=True, return_inverse=True)
    return selected[1:], (inverse[:-1].reshape_as(refs) - 1).to(torch.int32)


@triton.jit
def _mark_selected(
    REF, BITMAP, LENGTH: tl.constexpr, SLOTS: tl.constexpr, TILE: tl.constexpr
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = tl.load(REF + i, i < LENGTH, other=-1)
    valid = (i < LENGTH) & (slot >= 0) & (slot < SLOTS)
    value = (tl.full((TILE,), 1, tl.uint32) << (slot & 31)).to(tl.int32)
    tl.atomic_or(BITMAP + (slot >> 5), value, mask=valid, sem="relaxed")


@triton.jit
def _read_active(BITMAP, FLAGS, SLOTS: tl.constexpr, TILE: tl.constexpr):
    slot = tl.program_id(0) * TILE + tl.arange(0, TILE)
    word = tl.load(BITMAP + (slot >> 5), slot < SLOTS, other=0).to(tl.uint32)
    flag = (word >> (slot & 31)) & 1
    tl.store(FLAGS + slot, flag.to(tl.int32), slot < SLOTS)


@triton.jit
def _pack_active(PREFIX, FLAGS, SELECTED, SLOTS: tl.constexpr, TILE: tl.constexpr):
    slot = tl.program_id(0) * TILE + tl.arange(0, TILE)
    flag = tl.load(FLAGS + slot, slot < SLOTS, other=0)
    rank = tl.load(PREFIX + slot, slot < SLOTS, other=0) - 1
    tl.store(SELECTED + rank, slot, mask=(slot < SLOTS) & (flag != 0))


@triton.jit
def _remap_active(
    REF, PREFIX, LOCAL, LENGTH: tl.constexpr, SLOTS: tl.constexpr, TILE: tl.constexpr
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = tl.load(REF + i, i < LENGTH, other=-1)
    valid = (i < LENGTH) & (slot >= 0) & (slot < SLOTS)
    rank = tl.load(PREFIX + slot, valid, other=0) - 1
    tl.store(LOCAL + i, rank, mask=i < LENGTH)


def bitmap_plan(refs, nslots):
    """Count exact selected membership before reserving projected K/V."""
    if (
        refs.ndim != 2
        or refs.dtype != torch.int32
        or not refs.is_contiguous()
        or nslots <= 0
        or not refs.numel()
    ):
        raise ValueError("invalid bitmap reference layout")
    length = refs.numel()
    bitmap = torch.zeros(
        (triton.cdiv(nslots, 32),), dtype=torch.int32, device=refs.device
    )
    flags = torch.empty((nslots,), dtype=torch.int32, device=refs.device)
    _mark_selected[(triton.cdiv(length, 1024),)](
        refs, bitmap, length, nslots, 1024, num_warps=4
    )
    _read_active[(triton.cdiv(nslots, 512),)](bitmap, flags, nslots, 512, num_warps=4)
    prefix = torch.cumsum(flags, 0, dtype=torch.int32)
    n = int(prefix[-1].item())
    return flags, prefix, n


def bitmap_materialize(refs, nslots, flags, prefix, n):
    length = refs.numel()
    out = torch.empty((n,), dtype=torch.int32, device=refs.device)
    local = torch.empty_like(refs)
    _pack_active[(triton.cdiv(nslots, 512),)](
        prefix, flags, out, nslots, 512, num_warps=4
    )
    _remap_active[(triton.cdiv(length, 1024),)](
        refs, prefix, local, length, nslots, 1024, num_warps=4
    )
    return out, local


def compact_bitmap(refs, nslots):
    """Exact physical remap using a bounded bitmap instead of sorting all references."""
    flags, prefix, n = bitmap_plan(refs, nslots)
    return bitmap_materialize(refs, nslots, flags, prefix, n)


def build_logical_refs(context, q_rows, coherent, device):
    if context % PAGE or q_rows % QUERY_TILE or not 0 < q_rows < context // 2:
        raise ValueError("unsupported fixture query length")
    past = (context - q_rows) // 4
    universe = min(1024, past) if coherent else past
    stride = 31
    while math.gcd(stride, universe) != 1:
        stride += 2
    i = torch.arange(q_rows, dtype=torch.int32, device=device)
    j = torch.arange(TOPK_POOLS, dtype=torch.int32, device=device)
    start = i // QUERY_TILE * 23 if coherent else i * 1619
    pool = ((j[None, :] * stride + start[:, None]) % universe) + (past - universe)
    four = torch.arange(4, dtype=torch.int32, device=device)
    historical = (4 * pool[:, :, None] + four).reshape(q_rows, -1)
    pos = context - q_rows + i
    tail = (pos // 4 * 4)[:, None] + four
    tail = torch.where(tail <= pos[:, None], tail, -1)
    extra = torch.full(
        (q_rows, TOPK_WIDTH - 2052), -1, dtype=torch.int32, device=device
    )
    return torch.cat((historical, tail, extra), dim=1)


def physical_refs(logical, page_table):
    x = logical.clamp_min(0)
    pages = page_table[(x // PAGE).long()]
    return torch.where(logical < 0, -1, pages * PAGE + x % PAGE)


def stats(actual, expected):
    x, y = actual.float(), expected.float()
    delta = x - y
    return dict(
        finite=bool(torch.isfinite(x).all()),
        nrms=float(delta.norm() / y.norm().clamp_min(1e-12)),
        max_rel=float(delta.abs().max() / y.abs().max().clamp_min(1e-12)),
    )


def qualifies(v):
    return v["finite"] and v["nrms"] <= NRMS_LIMIT and v["max_rel"] <= MAX_REL_LIMIT


def time_call(call):
    call()
    torch.cuda.synchronize()
    walls, devices = [], []
    for _ in range(5):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        started = perf_counter()
        a.record()
        result = call()
        b.record()
        b.synchronize()
        walls.append((perf_counter() - started) * 1000)
        devices.append(a.elapsed_time(b))
        del result
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = call()
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - initial
    del result
    return dict(
        wall_ms=walls,
        device_span_ms=devices,
        median_wall_ms=median(walls),
        median_device_span_ms=median(devices),
        peak_delta_bytes=peak_delta,
    )


def main(context=CTX, q_sizes=(256, 1024), *, large=False):
    from flash_mla.flash_mla_interface import flash_mla_with_kvcache, get_mla_metadata
    from vllm_metax.models.glm5next.metax.sage21_prefill_kernels import (
        run_sage21_masked_mha_ctk64,
    )
    from vllm_metax.v1.attention.ops.mla_kv_int8_656 import (
        concat_and_cache_mla_int8_656,
    )

    if torch.cuda.device_count() != 1 or "C550" not in torch.cuda.get_device_name(0):
        raise RuntimeError("the pilot requires the isolated C550 GPU")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(512940)
    sm_scale = HEAD_DIM**-0.5
    phases = ("compact", "read_upcast", "kv_projection", "attention_and_mask")
    whole_chunk = large or os.environ.get("KERNVANE_MASKED_MHA_COMPACT_CHUNK") == "1"

    def emit(**row):
        print(json.dumps(row), flush=True)

    weight = torch.empty((HEADS, 2 * HEAD_DIM, LATENT), dtype=dtype, device=device)
    weight.normal_(std=LATENT**-0.5)
    wk = weight[:, :HEAD_DIM].contiguous()
    wv = weight[:, HEAD_DIM:].transpose(1, 2).contiguous()
    page_table = torch.randperm(context // PAGE, dtype=torch.int32, device=device)
    cache = torch.empty(
        (context // PAGE, PAGE, SLOT_BYTES), dtype=torch.int8, device=device
    )
    for start in range(0, context, 4096):
        n = min(4096, context - start)
        data = torch.empty((n, LATENT), dtype=dtype, device=device).normal_(std=0.65)
        positions = torch.arange(start, start + n, dtype=torch.int32, device=device)
        slots = physical_refs(positions, page_table)
        concat_and_cache_mla_int8_656(data, data[:, :0], cache, slots)
    torch.cuda.synchronize()

    def oracle(q, refs, samples):
        out = []
        for i in samples:
            idx = refs[i]
            live = idx[idx >= 0].long()
            record = cache.view(-1, SLOT_BYTES)[live].contiguous()
            integer = record[:, :LATENT].reshape(-1, 4, 128).float()
            scales = record[:, LATENT:528].contiguous().view(torch.float32)
            latent = (integer * scales.unsqueeze(-1)).reshape(-1, LATENT).to(dtype)
            kv = torch.nn.functional.linear(
                latent.float(), weight.flatten(0, 1).float()
            )
            k, v = kv.reshape(-1, HEADS, 2 * HEAD_DIM).split(HEAD_DIM, dim=-1)
            logits = torch.einsum("hd,nhd->hn", q[i].float(), k) * sm_scale
            out.append(torch.einsum("hn,nhd->hd", logits.softmax(dim=-1), v))
        return torch.stack(out)

    for q_rows in q_sizes:
        q = torch.empty((q_rows, HEADS, HEAD_DIM), dtype=dtype, device=device).normal_(
            std=0.7
        )
        group_rows = q_rows if whole_chunk else QUERY_TILE
        cu_q = torch.tensor([0, group_rows], dtype=torch.int32, device=device)
        for fixture in ("coherent", "scattered"):
            logical = build_logical_refs(context, q_rows, fixture == "coherent", device)
            refs = physical_refs(logical, page_table).contiguous()
            samples = [0, q_rows // 2, q_rows - 1]
            expected = oracle(q, refs, samples)
            metadata, _ = get_mla_metadata()
            native_out = torch.empty(
                (1, q_rows, PADDED_HEADS, LATENT), dtype=dtype, device=device
            )

            def current(
                q=q, q_rows=q_rows, metadata=metadata, refs=refs, native_out=native_out
            ):
                q_latent = torch.bmm(q.transpose(0, 1), wk).transpose(0, 1)
                padded = torch.zeros(
                    (1, q_rows, PADDED_HEADS, 576), dtype=dtype, device=device
                )
                padded[0, :, :HEADS, :LATENT] = q_latent
                raw, _lse = flash_mla_with_kvcache(
                    q=padded,
                    k_cache=cache.unsqueeze(-2),
                    block_table=None,
                    cache_seqlens=None,
                    head_dim_v=LATENT,
                    tile_scheduler_metadata=metadata,
                    is_fp8_kvcache=True,
                    indices=refs[None],
                    softmax_scale=sm_scale,
                    out=native_out,
                )
                return torch.bmm(
                    raw[0, :, :HEADS].transpose(0, 1).contiguous(), wv
                ).transpose(0, 1)

            old = stats(current()[samples], expected)
            if not qualifies(old):
                emit(
                    event="native_numerical_mismatch",
                    q_rows=q_rows,
                    fixture=fixture,
                    context=context,
                    numeric=old,
                )
                raise RuntimeError(
                    "the native INT8 MLA baseline must match its independent oracle"
                )
            emit(
                event="masked_int8_screen",
                arm="native_int8_sparse_mla",
                q_rows=q_rows,
                fixture=fixture,
                context=context,
                numeric=old,
                **time_call(current),
            )

            cover = []
            for i in range(0, q_rows, group_rows):
                inp = refs[i : i + group_rows]
                slots, remap = compact_references(inp, context)
                cover.append(slots.numel())
                if not torch.equal(
                    torch.where(remap >= 0, slots[remap.clamp_min(0).long()], -1),
                    inp,
                ):
                    raise RuntimeError("compaction changed physical membership")
                if whole_chunk:
                    alt, alt_remap = compact_bitmap(inp, context)
                    if not torch.equal(slots, alt) or not torch.equal(remap, alt_remap):
                        raise RuntimeError("bitmap and stable reindexing disagreed")
            emit(
                event="masked_int8_selection_density",
                q_rows=q_rows,
                context=context,
                fixture=fixture,
                query_tile=group_rows,
                projected_rows_per_tile=cover,
                all_history_rows=context,
            )
            if any(n <= 0 or n > MAX_SELECTED_PER_TILE for n in cover):
                # Bounded workspace: do not materialize a dense expanded cache.
                emit(
                    event="masked_int8_fallback",
                    q_rows=q_rows,
                    fixture=fixture,
                    context=context,
                    reason="tile_projection_budget",
                    max_selected=MAX_SELECTED_PER_TILE,
                )
                continue

            def candidate(
                compact,
                profile=None,
                *,
                q=q,
                refs=refs,
                q_rows=q_rows,
                group_rows=group_rows,
                cu_q=cu_q,
            ):
                outputs = []
                for i in range(0, q_rows, group_rows):
                    marks: list[torch.cuda.Event] = []

                    def boundary(marks=marks):
                        if profile is not None:
                            event = torch.cuda.Event(enable_timing=True)
                            event.record()
                            marks.append(event)

                    boundary()
                    selected, local = compact(refs[i : i + group_rows], context)
                    boundary()
                    latent = gather_selected(cache, selected)
                    boundary()
                    packed = torch.nn.functional.linear(latent, weight.flatten(0, 1))
                    k, v = packed.reshape(-1, HEADS, 2 * HEAD_DIM).split(
                        HEAD_DIM, dim=-1
                    )
                    boundary()
                    n = selected.numel()
                    cu_k = torch.tensor([0, n], dtype=torch.int32, device=device)
                    result = run_sage21_masked_mha_ctk64(
                        q=q[i : i + group_rows],
                        k=k,
                        v=v,
                        cu_seqlens_q=cu_q,
                        cu_seqlens_k=cu_k,
                        max_seqlen_q=group_rows,
                        max_seqlen_k=n,
                        topk_per_req=[local],
                        q_lens=[group_rows],
                        sm_scale=sm_scale,
                        causal=False,  # the exact input set is already causal
                    )
                    boundary()
                    if profile is not None:
                        profile.append(marks)
                    outputs.append(result)
                return torch.cat(outputs, dim=0)

            arms: tuple[tuple[str, Callable], ...] = (
                ("compact_int8_then_bf16_masked_mha", compact_references),
            )
            if whole_chunk:
                arms = (
                    ("chunk_unique_int8_then_masked_mha", compact_references),
                    ("chunk_bitmap_int8_then_masked_mha", compact_bitmap),
                )
            if large:
                arms = arms[1:]
            for arm, compact in arms:
                actual = candidate(compact)[samples]
                numeric = stats(actual, expected)
                against = stats(actual, current()[samples])
                if not qualifies(numeric) or not qualifies(against):
                    emit(
                        event="masked_int8_numerical_reject",
                        arm=arm,
                        q_rows=q_rows,
                        fixture=fixture,
                        context=context,
                        numeric=numeric,
                        vs_native=against,
                    )
                    continue
                stage_events: list[list[torch.cuda.Event]] = []
                candidate(compact, stage_events)
                torch.cuda.synchronize()
                stage_ms = {
                    stage: sum(t[i].elapsed_time(t[i + 1]) for t in stage_events)
                    for i, stage in enumerate(phases)
                }
                emit(
                    event="masked_int8_screen",
                    arm=arm,
                    q_rows=q_rows,
                    fixture=fixture,
                    context=context,
                    numeric=numeric,
                    vs_native=against,
                    measured_device_stage_ms=stage_ms,
                    **time_call(lambda compact=compact: candidate(compact)),
                )


def run_screen():
    with torch.inference_mode():
        if os.environ.get("KERNVANE_MASKED_MHA_LONG") == "1":
            for context in (131072, 262144, 524288):
                main(context, (1024,), large=True)
        else:
            main()
