# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Compile MetaX QSA specializations through the runner's JIT warmup registry."""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.model_executor.warmup.jit_warmup import VllmJitKernel

if TYPE_CHECKING:
    from vllm_metax.models.qwen4_exp.metax.qsa import Qwen4ExpQSAAttention


class QSASparseAttentionWarmup(VllmJitKernel["QSASparseAttentionWarmup.CompileKey"]):
    @dataclass(frozen=True)
    class CompileKey:
        cache_shape: tuple[int, ...]
        cache_stride: tuple[int, ...]
        cache_dtype: torch.dtype
        block_table_width: int
        num_query_heads: int
        selection_width: int
        num_spec_tokens: int = 5
        main_head_dim: int = 256
        norm_weight_dtype: torch.dtype = torch.bfloat16
        cos_sin_dtype: torch.dtype = torch.float32
        state_cache_shape: tuple[int, ...] = ()
        state_cache_stride: tuple[int, ...] = ()
        state_cache_dtype: torch.dtype = torch.bfloat16
        comp_cache_shape: tuple[int, ...] = ()
        comp_cache_stride: tuple[int, ...] = ()
        comp_cache_dtype: torch.dtype = torch.uint8
        index_n_heads: int = 4
        index_head_dim: int = 128
        compress_ratio: int = 4
        mrope_section: tuple[int, int, int] = (0, 0, 0)
        cache_has_rope_pos: bool = False

    def get_warmup_keys(self, layer: "Qwen4ExpQSAAttention") -> list[CompileKey]:
        # NOTE(metax): Registration happens during model construction; the real
        # cache layout and metadata become available before registry.warmup().
        cache = layer.kv_cache
        assert cache.numel(), "MetaX QSA KV cache must be bound before warmup"
        widths = layer._qsa_warmup_block_table_widths
        assert widths, "MetaX QSA metadata must be initialized before warmup"

        indexer = layer.indexer
        raw_cache = getattr(getattr(indexer, "raw_key_cache", None), "kv_cache", None)
        comp_cache = getattr(
            getattr(indexer, "compressed_key_cache", None), "kv_cache", None
        )
        if raw_cache is not None and raw_cache.numel():
            raw_shape = tuple(raw_cache.shape)
            raw_stride = tuple(raw_cache.stride())
            raw_dtype = raw_cache.dtype
        else:
            raw_shape = ()
            raw_stride = ()
            raw_dtype = torch.bfloat16
        if comp_cache is not None and comp_cache.numel():
            comp_shape = tuple(comp_cache.shape)
            comp_stride = tuple(comp_cache.stride())
            comp_dtype = comp_cache.dtype
        else:
            comp_shape = ()
            comp_stride = ()
            comp_dtype = getattr(indexer, "indexer_cache_dtype", torch.uint8)

        rot = getattr(indexer, "rotary_emb", None)
        cos_sin = getattr(rot, "cos_sin_cache", None)
        cos_sin_dtype = cos_sin.dtype if cos_sin is not None else torch.float32
        mrope_raw = getattr(rot, "mrope_section", None)
        mrope_section = (
            (int(mrope_raw[0]), int(mrope_raw[1]), int(mrope_raw[2]))
            if (mrope_raw is not None and len(mrope_raw) == 3)
            else (0, 0, 0)
        )
        raw_owner = getattr(indexer, "raw_key_cache", None)
        cache_has_rope_pos = (
            getattr(raw_owner, "rope_position_cache", None) is not None
            if raw_owner is not None
            else False
        )
        num_spec_tokens = max(0, int(getattr(layer, "_max_decode_query_len", 6)) - 1)
        norm_w = getattr(getattr(layer, "q_norm", None), "weight", None)
        norm_w_dtype = norm_w.dtype if norm_w is not None else torch.bfloat16

        return [
            self.CompileKey(
                cache_shape=tuple(cache.shape),
                cache_stride=tuple(cache.stride()),
                cache_dtype=cache.dtype,
                block_table_width=width,
                num_query_heads=layer.num_heads,
                selection_width=indexer.output_width,
                num_spec_tokens=num_spec_tokens,
                main_head_dim=layer.head_dim,
                norm_weight_dtype=norm_w_dtype,
                cos_sin_dtype=cos_sin_dtype,
                state_cache_shape=raw_shape,
                state_cache_stride=raw_stride,
                state_cache_dtype=raw_dtype,
                comp_cache_shape=comp_shape,
                comp_cache_stride=comp_stride,
                comp_cache_dtype=comp_dtype,
                index_n_heads=int(getattr(indexer, "index_n_heads", 4)),
                index_head_dim=int(getattr(indexer, "index_head_dim", 128)),
                compress_ratio=int(getattr(indexer, "compress_ratio", 4)),
                mrope_section=mrope_section,
                cache_has_rope_pos=cache_has_rope_pos,
            )
            for width in widths
        ]

    def compile(self, compile_key: CompileKey) -> None:
        from vllm_metax.models.qwen4_exp.metax.ops.qsa import (
            warmup_qsa_sparse_paged_attention,
        )

        # NOTE(metax): Preserve the bound allocation's physical strides without
        # allocating another KV cache during warmup.
        cache = torch.empty_strided(
            compile_key.cache_shape,
            compile_key.cache_stride,
            dtype=compile_key.cache_dtype,
            device="meta",
        )
        block_table = torch.empty(
            (1, compile_key.block_table_width), dtype=torch.int32, device="meta"
        )
        warmup_qsa_sparse_paged_attention(
            cache,
            block_table,
            num_query_heads=compile_key.num_query_heads,
            selection_width=compile_key.selection_width,
        )
        _warmup_metax_extra_kernels(cache, compile_key)


qsa_sparse_attention_warmup = QSASparseAttentionWarmup()

_METAX_EXTRA_WARMUP_DONE = False
_METAX_WIDTH_WARMUP_DONE: set[int] = set()


def _warmup_metax_extra_kernels(
    cache: torch.Tensor,
    compile_key: QSASparseAttentionWarmup.CompileKey,
) -> None:
    """Zero-VRAM startup warmup for MetaX C550 C++ extensions & Triton kernels
    so cold-start inference incurs zero mid-wave JIT latency spikes."""
    if os.environ.get("VLLM_METAX_EXTRA_WARMUP", "1") == "0":
        return

    import importlib
    import logging
    from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
    from vllm.triton_utils import triton

    logger = logging.getLogger(__name__)
    bt_width = compile_key.block_table_width

    # Per-block_table_width warmups: _qsa_prepare_kernel & _qsa_mqa_paged_prefill_kernel
    if bt_width not in _METAX_WIDTH_WARMUP_DONE:
        _METAX_WIDTH_WARMUP_DONE.add(bt_width)

        # A. _qsa_prepare_kernel for BOTH TILE_H_Q=2 (<=4096 toks) and TILE_H_Q=4 (>4096 toks)
        if compile_key.state_cache_shape and compile_key.comp_cache_shape:
            try:
                from vllm_metax.models.qwen4_exp.metax.ops.qsa_prepare import (
                    _qsa_prepare_kernel,
                )

                hq = compile_key.index_n_heads
                hd = compile_key.index_head_dim
                main_kv = cache.transpose(1, 2)
                main_hk = main_kv.shape[2]
                main_hq = compile_key.num_query_heads
                main_d = compile_key.main_head_dim
                nvfp4_w = 2 * (main_d // 2 + main_d // 16)
                main_is_nvfp4 = (
                    main_kv.dtype == torch.uint8 and main_kv.shape[-1] == nvfp4_w
                )
                q_out_dtype = (
                    torch.float16
                    if compile_key.comp_cache_dtype == torch.uint8
                    else torch.bfloat16
                )
                is_k_mrope = any(compile_key.mrope_section)
                _, mrope_h, mrope_w = compile_key.mrope_section

                T = 64
                t_q = TritonWarmupTensor(torch.bfloat16, shape=(T, hq * hd))
                t_k = TritonWarmupTensor(torch.bfloat16, shape=(T, hd))
                t_pos_1d = TritonWarmupTensor(torch.int64, shape=(T,))
                t_pos_2d = TritonWarmupTensor(torch.int64, shape=(3, T))
                t_cos_sin = TritonWarmupTensor(
                    compile_key.cos_sin_dtype, shape=(4096, hd // 2)
                )
                t_norm = TritonWarmupTensor(compile_key.norm_weight_dtype, shape=(hd,))
                t_q_out = TritonWarmupTensor(q_out_dtype, shape=(T, hq, hd))
                t_state = TritonWarmupTensor(
                    compile_key.state_cache_dtype,
                    shape=compile_key.state_cache_shape,
                    strides=compile_key.state_cache_stride,
                )
                t_comp = TritonWarmupTensor(
                    compile_key.comp_cache_dtype,
                    shape=compile_key.comp_cache_shape,
                    strides=compile_key.comp_cache_stride,
                )
                t_slots = TritonWarmupTensor(torch.int64, shape=(T,))
                t_bt = TritonWarmupTensor(torch.int32, shape=(8, bt_width))
                t_qsl = TritonWarmupTensor(torch.int32, shape=(9,))
                t_lpos = TritonWarmupTensor(torch.int64, shape=(T,))
                t_kwork = TritonWarmupTensor(torch.int32, shape=(T, 2))
                qkv_w = 2 * (main_hq + main_hk) * main_d
                t_main_qkv = TritonWarmupTensor(torch.bfloat16, shape=(T, qkv_w))
                t_main_norm = TritonWarmupTensor(
                    compile_key.norm_weight_dtype, shape=(main_d,)
                )
                t_main_qo = TritonWarmupTensor(
                    torch.bfloat16, shape=(T, main_hq, main_d)
                )
                t_main_cache = TritonWarmupTensor(
                    main_kv.dtype,
                    shape=tuple(main_kv.shape),
                    strides=tuple(main_kv.stride()),
                )

                t_pos_2d_odd = TritonWarmupTensor(torch.int64, shape=(3, T + 1))
                pos_variants = (
                    (
                        (False, t_pos_1d, 0, 1),
                        (True, t_pos_2d, T, 1),
                        (True, t_pos_2d_odd, T + 1, 1),
                    )
                    if is_k_mrope
                    else ((False, t_pos_1d, 0, 1),)
                )
                for is_2d, t_pos, p_sa, p_st in pos_variants:
                    for tile_h_q in (2, 4):
                        _qsa_prepare_kernel.warmup(
                            t_q,
                            hq * hd,
                            t_k,
                            hd,
                            t_pos,
                            p_sa,
                            p_st,
                            t_cos_sin,
                            t_norm,
                            t_norm,
                            1e-6,
                            t_q_out,
                            hq * hd,
                            hd,
                            t_state,
                            compile_key.state_cache_stride[0],
                            compile_key.state_cache_stride[1],
                            t_slots,
                            t_bt,
                            bt_width,
                            t_qsl,
                            t_lpos,
                            t_slots,
                            t_kwork,
                            t_comp,
                            compile_key.comp_cache_stride[0],
                            compile_key.comp_cache_stride[1],
                            T,
                            compile_key.state_cache_shape[0],
                            compile_key.comp_cache_shape[0],
                            T,
                            HQ=hq,
                            D=hd,
                            TILE_T_Q=2,
                            TILE_H_Q=tile_h_q,
                            COMPRESS_RATIO=compile_key.compress_ratio,
                            STATE_SIZE=compile_key.state_cache_shape[1],
                            COMP_PAGE_SIZE=compile_key.comp_cache_shape[1],
                            IS_2D_POSITIONS=is_2d,
                            IS_K_MROPE=is_k_mrope,
                            CACHE_HAS_ROPE_POS=compile_key.cache_has_rope_pos,
                            MROPE_H=mrope_h,
                            MROPE_W=mrope_w,
                            main_qkv_ptr=t_main_qkv,
                            main_qkv_stride_token=qkv_w,
                            main_q_norm_weight_ptr=t_main_norm,
                            main_k_norm_weight_ptr=t_main_norm,
                            main_eps=1e-6,
                            main_q_out_ptr=t_main_qo,
                            main_gate_out_ptr=t_main_qo,
                            main_cache_ptr=t_main_cache,
                            main_cache_stride_block=main_kv.stride(0),
                            main_cache_stride_token=main_kv.stride(1),
                            main_cache_stride_head=main_kv.stride(2),
                            main_slots_ptr=t_slots,
                            main_k_scale=1.0,
                            main_v_scale=1.0,
                            MAIN_HQ=main_hq,
                            MAIN_HK=main_hk,
                            MAIN_D=main_d,
                            MAIN_PAGE_SIZE=main_kv.shape[1],
                            MAIN_IS_NVFP4=main_is_nvfp4,
                            num_warps=1,
                            grid=(T * (main_hq + main_hk) + T,),
                        )
            except Exception as exc:
                logger.warning("Warmup _qsa_prepare_kernel skipped: %s", exc)

        # B. _qsa_mqa_paged_prefill_kernel (prefill indexer scoring)
        if compile_key.comp_cache_shape:
            try:
                from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import (
                    _qsa_mqa_paged_prefill_kernel,
                )

                hq = compile_key.index_n_heads
                hd = compile_key.index_head_dim
                page_size = compile_key.comp_cache_shape[1]
                is_fp8_uint8 = compile_key.comp_cache_dtype == torch.uint8
                q_dtype = torch.float16 if is_fp8_uint8 else torch.bfloat16
                tile_r = int(os.environ.get("VLLM_METAX_QSA_INDEXER_TILE_R", "16"))
                stages = int(os.environ.get("VLLM_METAX_QSA_INDEXER_STAGES", "1"))
                n_warps = int(os.environ.get("VLLM_METAX_QSA_INDEXER_WARPS", "4"))
                default_bn = (
                    "64" if is_fp8_uint8 else ("128" if page_size >= 128 else "64")
                )
                block_n = int(
                    os.environ.get("VLLM_METAX_QSA_INDEXER_BLOCK_N", default_bn)
                )
                default_kt = "32" if block_n == 64 else "16"
                k_tiles = int(
                    os.environ.get("VLLM_METAX_QSA_INDEXER_K_TILES", default_kt)
                )
                fast_page = (
                    block_n <= page_size
                    and os.environ.get("VLLM_METAX_QSA_INDEXER_FAST_PAGE", "1") != "0"
                )
                t_q = TritonWarmupTensor(q_dtype, shape=(64, hq, hd))
                t_kcache = TritonWarmupTensor(
                    compile_key.comp_cache_dtype,
                    shape=compile_key.comp_cache_shape,
                    strides=compile_key.comp_cache_stride,
                )
                t_pt = TritonWarmupTensor(torch.int32, shape=(8, bt_width))
                t_qsl = TritonWarmupTensor(torch.int32, shape=(9,))
                t_vis = TritonWarmupTensor(torch.int32, shape=(64,))
                # Cover both div16 (e.g. 560) and non-div16 (e.g. 280) logits_width strides
                stride_logits_cases = (
                    (page_size * 2, page_size)
                    if (page_size % 16 != 0)
                    else (page_size,)
                )
                for s_logits in stride_logits_cases:
                    t_logits = TritonWarmupTensor(torch.float32, shape=(64, s_logits))
                    for skip_le in (0, 512):
                        _qsa_mqa_paged_prefill_kernel.warmup(
                            t_q,
                            t_kcache,
                            t_pt,
                            t_qsl,
                            t_vis,
                            t_logits,
                            hq * hd,
                            hd,
                            compile_key.comp_cache_stride[0],
                            compile_key.comp_cache_stride[1],
                            bt_width,
                            s_logits,
                            64,
                            0,
                            bt_width,
                            compile_key.comp_cache_shape[0],
                            PAGE_SIZE=page_size,
                            NUM_HEADS=hq,
                            HEAD_DIM=hd,
                            TILE_R=tile_r,
                            BLOCK_N=block_n,
                            K_TILES=k_tiles,
                            STAGES=stages,
                            FAST_PAGE_LOOKUP=fast_page,
                            SKIP_LE_TOPK=skip_le,
                            IS_FP8_UINT8=is_fp8_uint8,
                            num_warps=n_warps,
                            grid=(1, 4, 1),
                        )
            except Exception as exc:
                logger.warning("Warmup _qsa_mqa_paged_prefill_kernel skipped: %s", exc)

    global _METAX_EXTRA_WARMUP_DONE
    if _METAX_EXTRA_WARMUP_DONE:
        return
    _METAX_EXTRA_WARMUP_DONE = True

    # 1. Preload precompiled C550 C++ extensions so first request has zero .so load latency
    for mod_path, fn_name in (
        ("vllm_metax.models.qwen4_exp.metax.ops.c550_ops", "get_qwen4_c550_ops"),
        (
            "vllm_metax.models.qwen4_exp.metax.ops.prefill_c550_ops",
            "get_qsa_sparse_mma_c550_ops",
        ),
        (
            "vllm_metax.models.qwen4_exp.metax.ops.prefill_c550_ops",
            "get_qsa_dense_mma_c550_ops",
        ),
        (
            "vllm_metax.models.qwen4_exp.metax.ops.decode_mma_c550_ops",
            "get_qsa_decode_mma_c550_ops",
        ),
    ):
        try:
            m = importlib.import_module(mod_path)
            getattr(m, fn_name)()
        except Exception as exc:
            logger.warning("C550 ext preload %s.%s skipped: %s", mod_path, fn_name, exc)

    # 2. GDN F2 fused prefill conv1d+post_conv (BLOCK_M in 16, 32, 64; dt_bias is bf16!)
    try:
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID
        from vllm_metax.models.qwen4_exp.metax.ops.gdn_prefill_fused import (
            _fused_conv1d_post_conv_f2_kernel,
        )

        L = 64
        t_qkv = TritonWarmupTensor(torch.bfloat16, shape=(L, 8192))
        t_w = TritonWarmupTensor(torch.bfloat16, shape=(8192, 4))
        t_cs = TritonWarmupTensor(
            torch.bfloat16, shape=(32, 8192, 3), strides=(3762176, 1, 8192)
        )
        t_i32 = TritonWarmupTensor(torch.int32, shape=(64,))
        t_bool = TritonWarmupTensor(torch.bool, shape=(64,))
        t_ab = TritonWarmupTensor(torch.bfloat16, shape=(L, 32))
        t_f32_32 = TritonWarmupTensor(torch.float32, shape=(32,))
        t_bf16_32 = TritonWarmupTensor(torch.bfloat16, shape=(32,))
        t_q = TritonWarmupTensor(torch.bfloat16, shape=(L, 16, 128))
        t_v = TritonWarmupTensor(torch.bfloat16, shape=(L, 32, 128))
        t_gb = TritonWarmupTensor(torch.float32, shape=(L, 32))
        for bm in (16, 32, 64):
            _fused_conv1d_post_conv_f2_kernel.warmup(
                t_qkv,
                t_w,
                t_cs,
                t_i32,
                t_bool,
                t_i32,
                t_i32,
                t_i32,
                t_ab,
                t_ab,
                t_f32_32,
                t_bf16_32,
                t_q,
                t_q,
                t_v,
                t_gb,
                t_gb,
                12288,
                4,
                1,
                3762176,
                1,
                8192,
                64,
                64,
                2048,
                2048,
                4096,
                pad_slot_id=PAD_SLOT_ID,
                null_block_id=NULL_BLOCK_ID,
                HAS_NULL_BLOCK=True,
                APPLY_L2NORM=True,
                L2NORM_EPS=1e-6,
                SOFTPLUS_THRESHOLD=20.0,
                BLOCK_M=bm,
                num_warps=4,
                num_stages=2,
                grid=(4, 4),
            )
    except Exception as exc:
        logger.warning("Warmup _fused_conv1d_post_conv_f2_kernel skipped: %s", exc)

    # 3. FLA GDN direct prefill kernels (chunk_o, chunk_scaled_dot_kkt)
    try:
        from vllm.third_party.flash_linear_attention.ops.chunk_o import (
            _chunk_fwd_kernel_o_direct,
        )
        from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
            _chunk_scaled_dot_kkt_fwd_kernel_direct,
        )

        T = 64
        t_q = TritonWarmupTensor(torch.bfloat16, shape=(1, T, 16, 128))
        t_v = TritonWarmupTensor(torch.bfloat16, shape=(1, T, 32, 128))
        t_h = TritonWarmupTensor(torch.bfloat16, shape=(1, 1, 32, 128, 128))
        t_g = TritonWarmupTensor(torch.float32, shape=(1, T, 32))
        t_A = TritonWarmupTensor(torch.float32, shape=(1, T, 32, 64))
        t_cu = TritonWarmupTensor(torch.int32, shape=(2,))
        t_ci = TritonWarmupTensor(torch.int32, shape=(1, 2))
        for _bk, _bv, _nw, _ns in ((64, 64, 4, 1),):
            _chunk_fwd_kernel_o_direct.warmup(
                t_q,
                t_q,
                t_v,
                t_h,
                t_g,
                t_v,
                t_cu,
                t_ci,
                128**-0.5,
                T=T,
                H=32,
                Hg=16,
                K=128,
                V=128,
                BT=64,
                BK=_bk,
                BV=_bv,
                USE_G=True,
                IS_VARLEN=True,
                num_warps=_nw,
                num_stages=_ns,
                grid=(2, 1, 32),
            )
        _chunk_scaled_dot_kkt_fwd_kernel_direct.warmup(
            k=t_q,
            beta=t_g,
            g=t_g,
            A=t_A,
            cu_seqlens=t_cu,
            chunk_indices=t_ci,
            T=T,
            H=32,
            Hg=16,
            K=128,
            BT=64,
            BK=64,
            IS_VARLEN=True,
            USE_G=True,
            num_warps=2,
            num_stages=1,
            grid=(1, 32),
        )
        from vllm.third_party.flash_linear_attention.ops.wy_fast import (
            _recompute_w_u_fwd_kernel_direct,
        )

        t_A_bf16 = TritonWarmupTensor(torch.bfloat16, shape=(1, T, 32, 64))
        _recompute_w_u_fwd_kernel_direct.warmup(
            k=t_q,
            v=t_v,
            beta=t_g,
            w=t_v,
            u=t_v,
            A=t_A_bf16,
            g=t_g,
            cu_seqlens=t_cu,
            chunk_indices=t_ci,
            T=T,
            H=32,
            Hg=16,
            K=128,
            V=128,
            BT=64,
            BK=64,
            BV=64,
            IS_VARLEN=True,
            num_warps=4,
            num_stages=2,
            grid=(1, 32),
        )
        from vllm.third_party.flash_linear_attention.ops.cumsum import (
            chunk_local_cumsum_scalar_kernel,
        )

        _cumsum_jit = getattr(
            getattr(chunk_local_cumsum_scalar_kernel, "fn", None), "fn", None
        )
        if _cumsum_jit is not None and hasattr(_cumsum_jit, "warmup"):
            for _cnw in (1, 2, 4, 8):
                _cumsum_jit.warmup(
                    t_g,
                    t_g,
                    t_cu,
                    t_ci,
                    T=T,
                    B=1,
                    H=32,
                    BT=64,
                    REVERSE=False,
                    IS_VARLEN=True,
                    HEAD_FIRST=False,
                    num_warps=_cnw,
                    grid=(1, 32),
                )
    except Exception as exc:
        logger.warning("Warmup FLA direct chunk_o/kkt skipped: %s", exc)

    # 4. FLA chunk_delta_h (chunk_offsets is int64 from cumsum!; num_warps in 2, 4; USE_SR in T, F)
    try:
        from vllm_metax.patch.bugfix.triton_support.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
        )

        T = 64
        t_k = TritonWarmupTensor(torch.bfloat16, shape=(1, T, 16, 128))
        t_u = TritonWarmupTensor(torch.bfloat16, shape=(1, T, 32, 128))
        t_g = TritonWarmupTensor(torch.float32, shape=(1, T, 32))
        t_h = TritonWarmupTensor(torch.bfloat16, shape=(1, 1, 32, 128, 128))
        t_ssm = TritonWarmupTensor(
            torch.float16,
            shape=(32, 32, 128, 128),
            strides=(3762176, 16384, 128, 1),
        )
        t_cu = TritonWarmupTensor(torch.int32, shape=(2,))
        t_coff_i64 = TritonWarmupTensor(torch.int64, shape=(2,))
        t_i32 = TritonWarmupTensor(torch.int32, shape=(2,))
        t_bool = TritonWarmupTensor(torch.bool, shape=(2,))
        for _nw in (2, 4):
            for _sr in (True, False):
                chunk_gated_delta_rule_fwd_kernel_h_blockdim64.warmup(
                    k=t_k,
                    v=t_u,
                    w=t_u,
                    v_new=t_u,
                    g=t_g,
                    gk=None,
                    h=t_h,
                    h0=t_ssm,
                    ht=t_ssm,
                    cu_seqlens=t_cu,
                    chunk_offsets=t_coff_i64,
                    T=T,
                    H=32,
                    Hg=16,
                    K=128,
                    V=128,
                    BT=64,
                    BV=32,
                    USE_EXP2=False,
                    h0_indices=t_i32,
                    has_initial_state_ptr=t_bool,
                    ht_indices=t_i32,
                    seq_lens=t_i32,
                    stride_h0_slot=3762176,
                    stride_ht_slot=3762176,
                    layer_id=0,
                    USE_SR=_sr,
                    num_warps=_nw,
                    num_stages=1,
                    grid=(4, 32),
                )
    except Exception as exc:
        logger.warning("Warmup chunk_delta_h skipped: %s", exc)

    # 5. WY-GDN verify (dt_bias is bf16!; cover mixed has_bidx=True + write_ssq=True/False)
    try:
        from vllm_metax.patch.enhancement.performance.gdn_mtp_triton import (
            _DeferredGDNState,
            _gdn_wy_verify_fp16_k64_kernel,
        )

        max_toks = _DeferredGDNState.MAX_TOKS
        t_qkv = TritonWarmupTensor(torch.bfloat16, shape=(48, 8192))
        t_ab = TritonWarmupTensor(torch.bfloat16, shape=(48, 32))
        t_f32_32 = TritonWarmupTensor(torch.float32, shape=(32,))
        t_bf16_32 = TritonWarmupTensor(torch.bfloat16, shape=(32,))
        t_st = TritonWarmupTensor(
            torch.float16,
            shape=(32, 32, 128, 128),
            strides=(3762176, 16384, 128, 1),
        )
        t_i32 = TritonWarmupTensor(torch.int32, shape=(64,))
        t_i64 = TritonWarmupTensor(torch.int64, shape=(64,))
        t_out = TritonWarmupTensor(torch.bfloat16, shape=(48, 32, 128))
        t_ssq = TritonWarmupTensor(torch.float32, shape=(48, 32, 4))
        t_rk = TritonWarmupTensor(torch.float32, shape=(max_toks, 16, 128))
        t_rd = TritonWarmupTensor(torch.float32, shape=(max_toks, 32, 128))
        t_rg = TritonWarmupTensor(torch.float32, shape=(max_toks, 32))
        l4_l8_cases = (
            ((False, False), (True, False), (True, True))
            if compile_key.num_spec_tokens >= 8
            else ((False, False), (True, False))
        )
        for bv in (32, 64):
            for need_l4, need_l8 in l4_l8_cases:
                for has_bidx, write_ssq in (
                    (False, True),
                    (True, True),
                    (True, False),
                    (False, False),
                ):
                    for is_first in (True, False):
                        _gdn_wy_verify_fp16_k64_kernel.warmup(
                            t_qkv,
                            t_ab,
                            t_ab,
                            t_f32_32,
                            t_bf16_32,
                            t_st,
                            t_i32,
                            t_i32,
                            t_i32,
                            t_i32 if has_bidx else None,
                            t_i32,
                            t_out,
                            t_ssq if write_ssq else t_out,
                            t_rk,
                            t_rd,
                            t_rg,
                            t_i32,
                            t_i64,
                            t_i64,
                            t_i32,
                            t_i32,
                            t_i32,
                            t_i32,
                            8192,
                            32,
                            32,
                            3762176,
                            6,
                            6,
                            8,
                            128**-0.5,
                            H=16,
                            HV=32,
                            K=128,
                            V=128,
                            BV=bv,
                            BK=64,
                            BT=16,
                            IS_FIRST_LAYER=is_first,
                            NEED_L4=need_l4,
                            NEED_L8=need_l8,
                            INPLACE_SPEC_SLOT=True,
                            HAS_BATCH_INDICES=has_bidx,
                            HAS_SEQ_LENS=True,
                            WRITE_SUM_SQ=write_ssq,
                            num_warps=1,
                            num_stages=1,
                            grid=(128 // bv, 8, 32),
                        )
    except Exception as exc:
        logger.warning("Warmup _gdn_wy_verify_fp16_k64_kernel skipped: %s", exc)

    # 6. Deferred GDN conv1d (stride_cs_idx in 1, 5, 6; HAS_BATCH_IDX in F, T; BN=256 W=2)
    try:
        from vllm_metax.patch.enhancement.performance.gdn_deferred_conv import (
            _gdn_spec_conv1d_deferred_kernel,
        )

        # Matches gdn_deferred_conv.py attach_mamba_ctx: slot_cap = max(8, k + 3)
        max_slots = max(8, compile_key.num_spec_tokens + 3)
        t_x = TritonWarmupTensor(torch.bfloat16, shape=(48, 8192))
        t_cs = TritonWarmupTensor(
            torch.bfloat16, shape=(32, 8192, 3), strides=(3762176, 1, 8192)
        )
        t_w = TritonWarmupTensor(torch.bfloat16, shape=(8192, 4))
        t_i32 = TritonWarmupTensor(torch.int32, shape=(64,))
        t_buf = TritonWarmupTensor(torch.bfloat16, shape=(32, 32, max_slots, 8192))
        spec_stride = max(2, compile_key.num_spec_tokens + 1)
        s_idx_cases = sorted({1, 5, 6, spec_stride})
        pairs = [(s, False) for s in s_idx_cases] + [(1, True)]
        for s_idx, has_b in pairs:
            _gdn_spec_conv1d_deferred_kernel.warmup(
                t_x,
                t_cs,
                t_w,
                t_w,
                t_x,
                t_i32,
                t_i32,
                t_i32,
                t_buf,
                t_i32,
                t_i32,
                t_i32,
                t_i32,
                8192,
                8192,
                3762176,
                8,
                0,
                dim=8192,
                stride_x_dim=1,
                stride_o_dim=1,
                stride_cs_dim=1,
                stride_cs_tok=8192,
                stride_w_dim=4,
                stride_w_width=1,
                stride_cs_idx=s_idx,
                MAX_REQS=32,
                MAX_SLOTS=max_slots,
                KERNEL_WIDTH=4,
                SILU_ACTIVATION=True,
                HAS_BIAS=False,
                HAS_BATCH_IDX=has_b,
                BLOCK_N=256,
                NULL_BLOCK_ID=0,
                num_warps=2,
                num_stages=1,
                grid=(8, 32),
            )
    except Exception as exc:
        logger.warning("Warmup _gdn_spec_conv1d_deferred_kernel skipped: %s", exc)

    # 7. Hybrid NVFP4 prefill Triton fallback (NUM_SPLITS=2 for 128 < num_tokens <= 1024)
    try:
        from vllm_metax.models.qwen4_exp.metax.ops.qsa_hybrid_prefill import (
            _qsa_dense_qpack_fp16_d64_kernel,
            _qsa_sparse_linear_fp16_d64_nospill_kernel,
        )

        L = 512
        sel_w = compile_key.selection_width
        idx_w = sel_w + 1
        num_tiles = triton.cdiv(sel_w, 32)
        t_q = TritonWarmupTensor(torch.bfloat16, shape=(L, 16, 256))
        t_kv = TritonWarmupTensor(
            torch.float16, shape=(L, 2, 256), strides=(256, L * 256, 1)
        )
        t_i32 = TritonWarmupTensor(torch.int32, shape=(L,))
        t_idx = TritonWarmupTensor(torch.int32, shape=(L, idx_w))
        t_po = TritonWarmupTensor(torch.float32, shape=(2, L, 16, 256))
        t_pl = TritonWarmupTensor(torch.float32, shape=(2, L, 16))
        t_out = TritonWarmupTensor(torch.bfloat16, shape=(L, 16, 256))
        for rev in (True, False):
            _qsa_dense_qpack_fp16_d64_kernel.warmup(
                t_q,
                t_kv,
                t_kv,
                t_i32,
                t_i32,
                t_i32,
                t_i32,
                t_po,
                t_pl,
                t_out,
                1.0,
                1.0,
                t_q,
                4096,
                256,
                L * 256,
                L * 256,
                4096,
                256,
                4096,
                256,
                1,
                L,
                64,
                STRIDE_K_TOK=256,
                STRIDE_V_TOK=256,
                Q_PACK=8,
                GROUP_SIZE=8,
                NUM_QUERY_HEADS=16,
                HEAD_DIM=256,
                NUM_SPLITS=2,
                BLOCK_N=32,
                REVERSE_QBLK=rev,
                num_warps=4,
                num_stages=1,
                grid=(64, 2, 2),
            )
        for nw_sp in (2, 1):
            _qsa_sparse_linear_fp16_d64_nospill_kernel.warmup(
                t_q,
                t_kv,
                t_kv,
                t_idx,
                t_i32,
                t_i32,
                t_i32,
                t_po,
                t_pl,
                t_out,
                1.0,
                1.0,
                t_q,
                4096,
                256,
                L * 256,
                L * 256,
                idx_w,
                4096,
                256,
                4096,
                256,
                64,
                1,
                L,
                STRIDE_K_TOK=256,
                STRIDE_V_TOK=256,
                TOPK=sel_w,
                NUM_TILES=num_tiles,
                GROUP_SIZE=8,
                NUM_QUERY_HEADS=16,
                HEAD_DIM=256,
                NUM_SPLITS=2,
                BLOCK_M=16,
                BLOCK_N=32,
                num_warps=nw_sp,
                num_stages=1,
                grid=(64, 2, 2),
            )
    except Exception as exc:
        logger.warning("Warmup qsa_hybrid_prefill fallback skipped: %s", exc)

    # 8. PLE short-conv prefill & mixed-batch spec kernels (token_idx *i32 and *i64)
    try:
        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
        from vllm_metax.models.qwen4_exp.common.ops.ple import (
            _ple_conv_kernel,
            _ple_conv_writeback_kernel,
        )

        C = 8192
        block_c = 512
        state_len = 9
        spec_qlen = compile_key.num_spec_tokens + 1
        state_w_spec = state_len + spec_qlen - 1
        launch_pdl = current_platform.is_arch_support_pdl()
        t_x = TritonWarmupTensor(torch.bfloat16, shape=(64, C))
        t_cs = TritonWarmupTensor(
            torch.bfloat16,
            shape=(32, C, state_w_spec),
            strides=(3762176, 1, C),
        )
        t_w = TritonWarmupTensor(torch.bfloat16, shape=(C, 4))
        t_i32 = TritonWarmupTensor(torch.int32, shape=(64,))
        t_i64 = TritonWarmupTensor(torch.int64, shape=(64,))
        t_bool = TritonWarmupTensor(torch.bool, shape=(64,))
        sidx_strides = (1, 2, 16)
        for mode, sqlen, sw, has_init, nw in (
            ("prefill", 1, state_len, True, 4),
            ("spec", spec_qlen, state_w_spec, False, 8),
        ):
            for has_tmap, t_tidx in ((False, t_i32), (True, t_i64)):
                for s_stride in sidx_strides:
                    _ple_conv_kernel.warmup(
                        t_x,
                        t_cs,
                        t_w,
                        t_x,
                        t_x,
                        t_i32,
                        t_i32,
                        t_i32 if mode == "spec" else None,
                        t_bool if has_init else None,
                        t_tidx,
                        has_tmap,
                        8,
                        4,
                        s_stride,
                        3762176,
                        C,
                        1,
                        C=C,
                        BLOCK_C=block_c,
                        STATE_LEN=state_len,
                        DILATION=3,
                        KERNEL_SIZE=4,
                        SPEC_QUERY_LEN=sqlen,
                        MODE=mode,
                        HAS_INIT=has_init,
                        NULL_STATE_ID=NULL_BLOCK_ID,
                        FUSE_RESIDUAL=True,
                        launch_pdl=launch_pdl,
                        num_warps=nw,
                        grid=(64, C // block_c),
                    )
                    _ple_conv_writeback_kernel.warmup(
                        t_x,
                        t_cs,
                        t_i32,
                        t_i32,
                        t_i32 if mode == "spec" else None,
                        t_bool if has_init else None,
                        t_tidx,
                        has_tmap,
                        s_stride,
                        3762176,
                        C,
                        1,
                        C=C,
                        BLOCK_C=block_c,
                        STATE_LEN=state_len,
                        SPEC_QUERY_LEN=sqlen,
                        STATE_WIDTH=sw,
                        MODE=mode,
                        HAS_INIT=has_init,
                        NULL_STATE_ID=NULL_BLOCK_ID,
                        num_warps=nw,
                        grid=(8, C // block_c),
                    )
    except Exception as exc:
        logger.warning("Warmup _ple_conv kernels skipped: %s", exc)
