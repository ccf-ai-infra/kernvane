# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Private C550 P-side NoPE Masked MHA candidate. Refuse unproved layouts."""

from collections import Counter
from functools import cache
import json
from typing import cast

import torch
from vllm.logger import init_logger
from vllm_metax.ops.c550_prefill_ops import (
    DEFAULT_PREFILL_MASKED_INT8_LEGACY_MAX_CTX,
    c550_bitmap_pack_and_remap,
    c550_bitmap_plan,
    c550_gather_int8_656_bf16,
    c550_merge_mha_segments,
    get_prefill_masked_int8_max_ctx,
    get_prefill_masked_int8_max_uniq,
    get_prefill_masked_int8_seg_k,
    get_prefill_ops_lib,
)

from ._kernvane_prefill_int8_masked_primitives import (
    HEAD_DIM,
    HEADS,
    LATENT,
    SLOT_BYTES,
    bitmap_materialize,
    bitmap_plan,
    gather_selected,
)

log = init_logger(__name__)
_counts: Counter[str] = Counter()
_max_selected: Counter[str] = Counter()
_calls = 0
_GROUP = 1024
_MAX_GROUP_SELECTED = 32768


@cache
def _c550():
    return "C550" in torch.cuda.get_device_name().upper()


def _note(kind, rows, ctx=0, selected=0, detail=None):
    global _calls
    _counts[kind] += 1
    _max_selected[kind] = max(_max_selected[kind], selected)
    _calls += 1
    if _counts[kind] == 1 or _calls % 16 == 0:
        log.info(
            "Kernvane masked-prefill %s",
            json.dumps(
                dict(
                    counts=dict(_counts),
                    max_selected=dict(_max_selected),
                    last=dict(
                        reason=kind,
                        q_rows=rows,
                        context=ctx,
                        selected=selected,
                        detail=detail,
                    ),
                ),
                separators=(",", ":"),
            ),
        )


def attempt(layer, q, cache, meta):
    from vllm_metax.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseImpl,
        FlashMLASparseMetadata,
        _fp8_kv_pages,
        in_piecewise_cudagraph,
        is_int8_kv_656_enabled,
        is_mx_mla_int4_enabled,
    )
    from vllm_metax.v1.attention.ops.mla_kv_mx_int4 import (
        mx_mla_int4_group_size,
        mx_mla_int4_row_bytes,
    )

    use_mx_mla_int4 = is_mx_mla_int4_enabled()
    mx_mla_gs = mx_mla_int4_group_size() if use_mx_mla_int4 else 0
    expected_slot_bytes = mx_mla_int4_row_bytes() if use_mx_mla_int4 else SLOT_BYTES

    impl = layer.impl
    rows = q.shape[0]
    if (
        not isinstance(impl, FlashMLASparseImpl)
        or not isinstance(meta, FlashMLASparseMetadata)
        or not (meta.num_actual_tokens > 0 and meta.num_decode_tokens == 0)
    ):
        return None
    if (
        torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
        or in_piecewise_cudagraph()
    ):
        _note("graph_fallback", rows)
        return None
    if not (
        meta.num_prefills >= 1
        and meta.fp8_use_mixed_batch
        and impl.dcp_world_size == 1
        and impl.pcp_world_size == 1
        and not impl.need_to_return_lse_for_decode
        and getattr(layer, "hisparse_cache", None) is None
        and layer.qk_rope_head_dim == 0
        and layer.kv_lora_rank == LATENT
        and layer.qk_nope_head_dim == layer.v_head_dim == HEAD_DIM
        and layer.kv_cache_dtype == "fp8_ds_mla"
        and (use_mx_mla_int4 or is_int8_kv_656_enabled())
        and q.ndim == 3
        and q.shape[1] in (8, HEADS)
        and q.shape[2] == HEAD_DIM
        and q.dtype == torch.bfloat16
        and q.is_cuda
        and q.stride(-1) == 1
        and _c550()
        and 256 <= rows <= 16384
        and meta.num_actual_tokens == rows
        and meta.block_size > 0
        and meta.block_table.shape[0] >= meta.num_prefills
        and meta.seq_lens.numel() >= meta.num_prefills
        and getattr(impl._indexer, "indexer_kv_dtype", None) == "int8"
        and getattr(impl._indexer, "index_kpool", None) == 4
    ):
        _note(
            "layout_fallback",
            rows,
            detail=dict(
                mixed=meta.fp8_use_mixed_batch,
                prefills=meta.num_prefills,
                actual=meta.num_actual_tokens,
                prefill_tokens=meta.num_actual_tokens - meta.num_decode_tokens,
                q_shape=list(q.shape),
                q_stride=q.stride(-1),
                dcp=impl.dcp_world_size,
                pcp=impl.pcp_world_size,
                lse=impl.need_to_return_lse_for_decode,
                cache_type=layer.kv_cache_dtype,
                indexer_dtype=getattr(impl._indexer, "indexer_kv_dtype", None),
                block=meta.block_size,
                seq_rows=meta.seq_lens.numel(),
            ),
        )
        return None
    weight = getattr(layer.kv_b_proj, "weight", None)
    refs = impl.topk_indices_buffer
    if not (
        weight is not None
        and weight.dtype == torch.bfloat16
        and weight.device == q.device
        and weight.shape == (q.shape[1] * 2 * HEAD_DIM, LATENT)
        and layer.kv_b_proj.gather_output is False
        and layer.kv_b_proj.bias is None
        and refs is not None
        and refs.ndim == 2
        and refs.shape[0] >= rows
        and refs.dtype == torch.int32
        and refs.is_contiguous()
    ):
        _note(
            "projection_fallback",
            rows,
            detail=dict(
                weight_shape=list(weight.shape) if weight is not None else None,
                weight_dtype=str(weight.dtype) if weight is not None else None,
                gather=layer.kv_b_proj.gather_output,
                bias=layer.kv_b_proj.bias is not None,
                refs_shape=list(refs.shape) if refs is not None else None,
                refs_contiguous=refs.is_contiguous() if refs is not None else None,
            ),
        )
        return None
    page_size = meta.block_size
    pages, block_stride_rows = _fp8_kv_pages(cache, page_size)
    row_stride_blk = block_stride_rows if block_stride_rows is not None else page_size
    if (
        pages.ndim != 3
        or pages.shape[1:]
        != (page_size if use_mx_mla_int4 else 64, expected_slot_bytes)
        or pages.stride(-1) != 1
        or pages.dtype not in (torch.int8, torch.uint8)
    ):
        _note("cache_fallback", rows)
        return None

    def _gather_phys_slots(phys_slots: torch.Tensor) -> torch.Tensor:
        if use_mx_mla_int4:
            from kernvane_kernels.ops.mx_mla_int4 import mx_mla_int4_gather_upconvert

            return mx_mla_int4_gather_upconvert(
                pages.view(torch.uint8),
                phys_slots.to(torch.int64),
                group_size=mx_mla_gs,
            )
        return gather_selected(pages.view(torch.int8), phys_slots.to(torch.int32))

    def _gather_logical(
        logical_idx: torch.Tensor, bt_row: torch.Tensor
    ) -> torch.Tensor:
        if use_mx_mla_int4:
            phys = bt_row[(logical_idx // page_size).long()].to(
                torch.int64
            ) * row_stride_blk + (logical_idx % page_size).to(torch.int64)
            return _gather_phys_slots(phys)
        latent_i8 = c550_gather_int8_656_bf16(
            pages.view(torch.int8),
            logical_idx,
            block_table=bt_row,
            page_size=page_size,
            row_stride_blk=row_stride_blk,
        )
        if latent_i8 is not None:
            return latent_i8
        phys = (
            bt_row[(logical_idx // page_size).long()] * row_stride_blk
            + (logical_idx % page_size)
        ).to(torch.int32)
        return gather_selected(pages.view(torch.int8), phys)

    num_reqs = int(meta.num_prefills)
    max_blk_ctx = meta.block_table.shape[1] * page_size
    max_ctx = get_prefill_masked_int8_max_ctx()
    # For MX-MLA-288/320, single-segment native bitmap Masked-MHA beats absorbed
    # sparse decode by 1.1x-2.2x up to 1M context when n_uniq <= seg_k (gated below).
    if use_mx_mla_int4 and get_prefill_ops_lib() is not None:
        max_ctx = max(max_ctx, 1_048_576)
    if num_reqs > 1:
        qsl_t = getattr(meta, "query_start_loc", None)
        if qsl_t is None or qsl_t.numel() < num_reqs + 1:
            _note("multiprefill_no_qsl", rows)
            return None
        qsl = qsl_t[: num_reqs + 1].tolist()
        slens = meta.seq_lens[:num_reqs].tolist()
        tot_k = sum(int(x) for x in slens)
        if (
            qsl[-1] != rows
            or tot_k > min(32768, max_ctx)
            or any(int(x) <= 0 or int(x) > max_blk_ctx for x in slens)
        ):
            _note("multiprefill_fallback", rows, tot_k)
            return None
        from vllm_metax.models.glm5next.metax.sage21_prefill_kernels import (
            run_sage21_masked_mha_ctk64,
        )

        local_heads = q.shape[1]
        slots_parts = []
        topk_list = []
        q_lens = []
        cuk_list = [0]
        for b in range(num_reqs):
            qs, qe = int(qsl[b]), int(qsl[b + 1])
            cb = int(slens[b])
            idx_b = torch.arange(cb, device=q.device, dtype=torch.int32)
            page_b = meta.block_table[b, (idx_b // page_size).long()]
            slots_parts.append(
                page_b.to(torch.int64) * row_stride_blk
                + (idx_b % page_size).to(torch.int64)
            )
            topk_list.append(refs[qs:qe])
            q_lens.append(qe - qs)
            cuk_list.append(cuk_list[-1] + cb)
        all_slots = torch.cat(slots_parts, dim=0)
        latent = _gather_phys_slots(all_slots)
        k, v = (
            layer.kv_b_proj(latent)[0]
            .view(tot_k, local_heads, 2 * HEAD_DIM)
            .split(HEAD_DIM, dim=-1)
        )
        cuq = torch.tensor(qsl, device=q.device, dtype=torch.int32)
        cuk = torch.tensor(cuk_list, device=q.device, dtype=torch.int32)
        out = cast(
            torch.Tensor,
            run_sage21_masked_mha_ctk64(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cuq,
                cu_seqlens_k=cuk,
                max_seqlen_q=max(q_lens),
                max_seqlen_k=max(int(x) for x in slens),
                topk_per_req=topk_list,
                q_lens=q_lens,
                sm_scale=impl.softmax_scale,
                causal=False,
            ),
        )
        _note("hit_varlen", rows, tot_k, tot_k)
        return out.reshape(rows, local_heads * HEAD_DIM)

    ctx = int(meta.seq_lens[0].item())
    if not rows <= ctx <= max_blk_ctx:
        _note("sequence_fallback", rows, ctx)
        return None
    # Cap default single-request masked MHA at ctx <= 32768 (single-shot path).
    # Above 32K, the multi-group bitmap loop (_GROUP=1024) incurs per-group
    # atomics, .item() CPU-GPU syncs, and repeated kv_b_proj calls that regress
    # 64K-480K prefill vs absorbed MQA. Override via
    # KERNVANE_PREFILL_MASKED_INT8_MAX_CTX for explicit bitmap benchmarking.
    if ctx > max_ctx:
        _note("long_ctx_fallback", rows, ctx)
        return None
    # Fast single-shot path for ctx <= 32768: avoids redundant kv_b_proj,
    # _mark_selected atomics, and .item() CPU-GPU syncs (eliminating TP8 rank skew).
    if ctx <= 32768:
        from vllm_metax.models.glm5next.metax.sage21_prefill_kernels import (
            run_sage21_masked_mha_ctk64,
        )

        local_heads = q.shape[1]
        idx = torch.arange(ctx, device=q.device, dtype=torch.int32)
        latent = _gather_logical(idx, meta.block_table[0])
        k, v = (
            layer.kv_b_proj(latent)[0]
            .view(ctx, local_heads, 2 * HEAD_DIM)
            .split(HEAD_DIM, dim=-1)
        )
        cuq = torch.tensor([0, rows], device=q.device, dtype=torch.int32)
        cuk = torch.tensor([0, ctx], device=q.device, dtype=torch.int32)
        out = cast(
            torch.Tensor,
            run_sage21_masked_mha_ctk64(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cuq,
                cu_seqlens_k=cuk,
                max_seqlen_q=rows,
                max_seqlen_k=ctx,
                topk_per_req=[refs[:rows]],
                q_lens=[rows],
                sm_scale=impl.softmax_scale,
                causal=False,
            ),
        )
        _note("hit_singleshot", rows, ctx, ctx)
        return out.reshape(rows, local_heads * HEAD_DIM)

    # Native C550 whole-chunk & segmented online-softmax Masked MHA for 32K-512K.
    # Uses 128 KB L2-resident wave64 bitmap compaction (1 host sync per layer)
    # and splits unique KV into <= seg_k segments merged via exact FP32 LSE.
    if get_prefill_ops_lib() is not None:
        local_heads = q.shape[1]
        seg_k = get_prefill_masked_int8_seg_k()
        if local_heads > 8:
            seg_k = min(seg_k, 32768)
        max_uniq = get_prefill_masked_int8_max_uniq()

        sub_refs = refs[:rows]
        plan = c550_bitmap_plan(sub_refs, ctx)
        if plan is None:
            _note("native_plan_fallback", rows, ctx)
            return None
        bufs, n_uniq = plan
        # For MX-MLA-288/320 at 64K-1M, multi-segment projection regresses up to 6x
        # on wide long-range retrieval; strictly gate to single-segment (n_uniq <= seg_k).
        eff_max_uniq = seg_k if use_mx_mla_int4 else max_uniq
        if n_uniq <= 0 or n_uniq > eff_max_uniq:
            _note("density_fallback", rows, ctx, n_uniq)
            return None

        # Reserve headroom for one projected K/V segment + CTK64 mask workspace.
        seg_max = min(n_uniq, seg_k)
        need_bytes = (
            seg_max * local_heads * 2 * HEAD_DIM * 2
            + rows * ((seg_max + 63) // 64) * 8
            + (256 << 20)
        )
        free, _ = torch.cuda.mem_get_info(q.device)
        reclaimable = torch.cuda.memory_reserved(
            q.device
        ) - torch.cuda.memory_allocated(q.device)
        if free + reclaimable < need_bytes:
            _note("headroom_fallback", rows, ctx, n_uniq)
            return None

        from vllm_metax.models.glm5next.metax.sage21_prefill_kernels import (
            run_sage21_masked_mha_ctk64,
        )

        selected = torch.empty((n_uniq,), dtype=torch.int32, device=q.device)
        local_refs = torch.empty_like(sub_refs)
        signed = pages.view(torch.int8)
        bt0 = meta.block_table[0]
        cuq = torch.tensor([0, rows], device=q.device, dtype=torch.int32)

        if n_uniq <= seg_k:
            c550_bitmap_pack_and_remap(
                sub_refs,
                bufs,
                selected,
                local_refs,
                ctx,
                seg_start=0,
                seg_end=0,
                do_pack=True,
            )
            latent = _gather_logical(selected, bt0)
            assert latent is not None
            k, v = (
                layer.kv_b_proj(latent)[0]
                .view(n_uniq, local_heads, 2 * HEAD_DIM)
                .split(HEAD_DIM, dim=-1)
            )
            cuk = torch.tensor([0, n_uniq], device=q.device, dtype=torch.int32)
            out = cast(
                torch.Tensor,
                run_sage21_masked_mha_ctk64(
                    q=q,
                    k=k,
                    v=v,
                    cu_seqlens_q=cuq,
                    cu_seqlens_k=cuk,
                    max_seqlen_q=rows,
                    max_seqlen_k=n_uniq,
                    topk_per_req=[local_refs],
                    q_lens=[rows],
                    sm_scale=impl.softmax_scale,
                    causal=False,
                ),
            )
            _note("hit_native_compact", rows, ctx, n_uniq)
            return out.reshape(rows, local_heads * HEAD_DIM)

        acc_out: torch.Tensor | None = None
        acc_lse: torch.Tensor | None = None
        for s_idx, seg_start in enumerate(range(0, n_uniq, seg_k)):
            seg_end = min(seg_start + seg_k, n_uniq)
            seg_len = seg_end - seg_start
            c550_bitmap_pack_and_remap(
                sub_refs,
                bufs,
                selected,
                local_refs,
                ctx,
                seg_start=seg_start,
                seg_end=seg_end,
                do_pack=(s_idx == 0),
            )
            latent = c550_gather_int8_656_bf16(
                signed,
                selected[seg_start:seg_end],
                block_table=bt0,
                page_size=page_size,
                row_stride_blk=row_stride_blk,
            )
            assert latent is not None
            k, v = (
                layer.kv_b_proj(latent)[0]
                .view(seg_len, local_heads, 2 * HEAD_DIM)
                .split(HEAD_DIM, dim=-1)
            )
            cuk = torch.tensor([0, seg_len], device=q.device, dtype=torch.int32)
            seg_out, seg_lse = cast(
                tuple[torch.Tensor, torch.Tensor],
                run_sage21_masked_mha_ctk64(
                    q=q,
                    k=k,
                    v=v,
                    cu_seqlens_q=cuq,
                    cu_seqlens_k=cuk,
                    max_seqlen_q=rows,
                    max_seqlen_k=seg_len,
                    topk_per_req=[local_refs],
                    q_lens=[rows],
                    sm_scale=impl.softmax_scale,
                    causal=False,
                    return_softmax_lse=True,
                ),
            )
            if acc_out is None:
                acc_out = seg_out
                acc_lse = seg_lse
            else:
                assert acc_lse is not None
                c550_merge_mha_segments(acc_out, acc_lse, seg_out, seg_lse)
        assert acc_out is not None
        _note("hit_native_segmented", rows, ctx, n_uniq)
        return acc_out.reshape(rows, local_heads * HEAD_DIM)

    # Legacy Triton bitmap fallback: keep 32K default guard when native lib is absent.
    if use_mx_mla_int4 or ctx > DEFAULT_PREFILL_MASKED_INT8_LEGACY_MAX_CTX:
        _note("long_ctx_no_native_fallback", rows, ctx)
        return None

    free, _ = torch.cuda.mem_get_info(q.device)
    reclaimable = torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(
        q.device
    )
    if free + reclaimable < (512 << 20) + rows * refs.shape[1] * 4:
        _note("headroom_fallback", rows, ctx)
        return None

    # Plan every tile first. If even one is unsupported, use the unmodified
    # Sparse MLA path for the whole call, keeping output and metadata untouched.
    plans = []
    max_selected = 0
    for start in range(0, rows, _GROUP):
        sub = refs[start : min(start + _GROUP, rows)]
        flags, prefix, n = bitmap_plan(sub, ctx)
        max_selected = max(max_selected, n)
        if not 0 < n <= _MAX_GROUP_SELECTED:
            _note("density_fallback", rows, ctx, max_selected)
            return None
        selected, local = bitmap_materialize(sub, ctx, flags, prefix, n)
        page = meta.block_table[0, (selected // page_size).long()]
        slots = (page * row_stride_blk + selected % page_size).to(torch.int32)
        plans.append((start, sub.shape[0], slots, local))

    from vllm_metax.models.glm5next.metax.sage21_prefill_kernels import (
        run_sage21_masked_mha_ctk64,
    )

    signed = pages.view(torch.int8)
    outputs: list[torch.Tensor] = []
    for start, count, slots, local in plans:
        latent = gather_selected(signed, slots)
        projected = layer.kv_b_proj(latent)[0].view(-1, q.shape[1], 2 * HEAD_DIM)
        k, v = projected.split(HEAD_DIM, dim=-1)
        cuq = torch.tensor([0, count], device=q.device, dtype=torch.int32)
        cuk = torch.tensor([0, slots.numel()], device=q.device, dtype=torch.int32)
        outputs.append(
            cast(
                torch.Tensor,
                run_sage21_masked_mha_ctk64(
                    q=q[start : start + count],
                    k=k,
                    v=v,
                    cu_seqlens_q=cuq,
                    cu_seqlens_k=cuk,
                    max_seqlen_q=count,
                    max_seqlen_k=slots.numel(),
                    topk_per_req=[local],
                    q_lens=[count],
                    sm_scale=impl.softmax_scale,
                    causal=False,
                ),
            )
        )
    out = torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
    _note("hit", rows, ctx, max_selected)
    return out.reshape(rows, q.shape[1] * HEAD_DIM)
