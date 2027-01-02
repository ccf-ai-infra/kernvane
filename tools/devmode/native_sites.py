# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Instance-local C550 TP compute adapters. No collective wrappers."""

import ctypes as ct
import math
import os

import torch
from edit_sites import Binding, MISSING, BF, guarded, pages
from live_graph import SIZES, require
from vllm_compat import find_attention, find_local_gemm, find_moe_sum_target


def bind_launch(cache, site, lib, digest):
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    sig = {
        "gemm": [p] * 5 + [i, i, p],
        "moe_sum": [p] * 4 + [i, p],
        "attn": [p] * 8 + [i] * 9 + [f, p],
    }
    fn = cache.recent.get(digest)
    if fn is None:
        fn = getattr(lib, "kv_" + site + "_v1")
        fn.argtypes = sig[site]
        fn.restype = i
        cache.recent.put(digest, fn)

    get_error = lib.mcGetLastError
    get_error.argtypes = []
    get_error.restype = i
    capture = lib.mcStreamIsCapturing
    capture.argtypes = [p, ct.POINTER(i)]
    capture.restype = i

    def run(*args):
        if site == "attn":
            q, kv, tab, lens, out, hits, fault, scale = args
            m, h, d = q.shape
            require(
                h in (4, 8)
                and d == 128
                and q.shape == out.shape
                and q.stride()[1:] == out.stride()[1:] == (128, 1)
                and q.stride(0) >= 128 * h
                and out.stride(0) >= 128 * h
                and kv.ndim == 4
                and kv.shape[1:] == (h // 4, 16, 256)
                and kv.shape[0] > 1
                and kv.stride(-1) == 1
                and kv.stride(0) == 16 * (h // 4) * 256
                and kv.stride(2) == 256 * (h // 4)
                and (h == 4 or kv.stride(1) == 256)
                and tab.ndim == 2
                and tab.stride(1) == 1
                and tab.shape[0] >= m
                and tab.shape[1] >= 16
                and tab.stride(0) >= 16
                and lens.ndim == 1
                and lens.numel() >= m
                and lens.is_contiguous()
                and fault.shape == (8,)
                and fault.is_contiguous()
                and lens.dtype == tab.dtype == fault.dtype == torch.int32
                and q.dtype == kv.dtype == out.dtype == BF
                and kv.numel() < 2**31
                and all(0 <= s < 2**27 for x in (kv, q, out, tab) for s in x.stride())
                and math.isclose(scale, 128**-0.5, rel_tol=1e-6),
                f"invalid GQA ABI: {[(t.shape, t.stride(), t.dtype) for t in (q, kv, tab, lens, out)]}",
            )
            ptrs = (q, kv, tab, lens, out, hits, cache.witness, fault)
            vals = (
                m,
                h,
                kv.shape[0],
                q.stride(0),
                *kv.stride()[:3],
                tab.stride(0),
                out.stride(0),
                scale,
            )
        elif site == "gemm":
            x, w, out, hits = args
            m, k = x.shape
            require(
                k in (512, 1024)
                and w.shape == (4096, k)
                and out.shape == (m, 4096)
                and all(t.dtype == BF and t.is_contiguous() for t in (x, w, out)),
                "bad GEMM ABI",
            )
            ptrs = (x, w, out, hits, cache.witness)
            vals = (m, k)
        else:
            x, out, hits = args
            m = x.shape[0]
            require(
                x.shape == (m, 8, 2048)
                and out.shape == (m, 2048)
                and all(t.dtype == BF and t.is_contiguous() for t in (x, out)),
                "bad MoE sum ABI",
            )
            ptrs = (x, out, hits, cache.witness)
            vals = (m,)
        require(
            m in SIZES
            and hits.numel() == 1
            and hits.dtype == torch.int32
            and all(t.device == cache.device for t in ptrs),
            "wrong device or unsupported rows",
        )
        stream = torch.cuda.current_stream(cache.device).cuda_stream
        # MACA's error slot is host-thread-local, not per launch. Distinguish
        # a previous implicit/default-stream query from a failed launch.
        params = tuple(t.data_ptr() for t in ptrs)
        prior = get_error()
        if prior:
            status = i(-1)
            if (
                prior != 906
                or not stream
                or capture(stream, ct.byref(status)) != 0
                or status.value != 1
                or get_error() != 0
            ):
                raise RuntimeError(
                    f"{site} pre-launch error {prior} (capture={status.value})"
                )
        err = fn(*params, *vals, stream)
        if err:
            raise RuntimeError(f"{site} launch failed: {err} (prior={prior})")
        return prior

    return run


class LocalCompute(Binding):
    """One explicit compute method in layer zero, ahead of any TP reduction."""

    def __init__(self, worker, s, site):
        self.s = s
        self.site = site
        self.seen = set()
        self.attr = "forward"
        self.tp = worker.vllm_config.parallel_config.tensor_parallel_size
        model = worker.get_model()
        site_path = os.getenv("KERNVANE_DEV_SITE_PATH")
        if site == "gemm":
            self.proj, self.target, self.attr = find_local_gemm(
                model, site_path=site_path
            )
            self.weight = self.proj.weight
            require(
                self.weight.ndim == 2
                and self.weight.shape[0] == 4096
                and self.weight.shape[1] in (512, 1024)
                and self.weight.dtype == BF
                and self.weight.is_contiguous()
                and getattr(self.proj, "bias", None) is None,
                f"expected local BF16 projection matching native_gemm ABI: "
                f"{tuple(self.weight.shape)}",
            )
            self.out_features, self.in_features = map(int, self.weight.shape)
        elif site == "attn":
            self.layer, t = find_attention(model, site_path=site_path)
            self.target = t
            self.scale = float(t.scale)
            self.num_heads = int(t.num_heads)
            self.num_kv_heads = int(t.num_kv_heads)
            self.head_size = int(t.head_size)
            require(
                self.num_heads in (4, 8)
                and self.num_kv_heads > 0
                and self.num_heads == 4 * self.num_kv_heads
                and self.head_size == 128
                and t.dcp_world_size == 1
                and worker.vllm_config.model_config.max_model_len == 256
                and t.alibi_slopes is None
                and t.sliding_window == (-1, -1)
                and not t.logits_soft_cap
                and math.isclose(
                    self.scale, self.head_size**-0.5, rel_tol=1e-6
                ),
                "expected short GQA decode matching native_attn ABI",
            )
        elif site == "moe_sum":
            mlp, self.target = find_moe_sum_target(model, site_path=site_path)
            self.attr = "moe_sum"
            hf = getattr(worker.vllm_config.model_config, "hf_config", None)
            self.topk = int(getattr(hf, "num_experts_per_tok", 8))
            self.hidden_size = int(getattr(hf, "hidden_size", 2048))
            require(
                not getattr(mlp, "enable_eplb", False)
                and getattr(mlp, "shared_expert", None) is None
                and self.topk == 8
                and self.hidden_size == 2048,
                f"unsupported routed experts for native_moe_sum ABI: "
                f"topk={self.topk}, hidden={self.hidden_size}",
            )
        else:
            raise ValueError("unknown local operator")
        self.was = vars(self.target).get(self.attr, MISSING)
        self.original = getattr(self.target, self.attr)

    def forward(self, *a, **kw):
        from vllm.v1.worker.gpu.cudagraph_utils import is_capturing_full_cudagraph

        if not is_capturing_full_cudagraph():
            return self.original(*a, **kw)
        if self.site == "attn":
            return self.attention(*a, **kw)
        if self.site == "gemm":
            if self.attr == "apply":
                layer = a[0]
                x = a[1]
                bias = a[2] if len(a) > 2 else kw.get("bias")
                if layer is not self.proj:
                    return self.original(*a, **kw)
                w = layer.weight
                require(
                    w is self.weight and bias is None and set(kw).issubset({"bias"}),
                    "wrong projection",
                )
            else:
                layer, x, w, bias = a
                require(
                    layer is self.proj and w is self.weight and bias is None and not kw,
                    "wrong projection",
                )
            self.seen.add(x.shape[0])
            y = x.new_empty((x.shape[0], self.out_features))
            self.s.impl.run(x, w, y, self.s.hits)
            return y
        x, out, *extra = a
        require(
            not kw and len(extra) in (0, 2) and (not extra or extra[1] is None),
            "expert map unsupported",
        )
        self.seen.add(x.shape[0])
        self.s.impl.run(x, out, self.s.hits)

    def attention(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        meta = attn_metadata
        require(
            layer is self.layer
            and meta is not None
            and meta.max_query_len == 1
            and output_scale is None
            and output_block_scale is None
            and query.shape[1] == self.num_heads,
            "unexpected decode query",
        )
        self.seen.add(query.shape[0])
        self.s.impl.run(
            query,
            kv_cache,
            meta.block_table,
            meta.seq_lens,
            output,
            self.s.hits,
            self.s.fault,
            self.scale,
        )
        return output

    def validate(self):
        s = self.s
        gen = torch.Generator(device=s.device).manual_seed(740)
        checks = []
        for m in SIZES:
            if self.site == "gemm":
                x = torch.randn(
                    (m, self.in_features), device=s.device, dtype=BF, generator=gen
                )
                if self.attr == "apply":
                    ref = self.original(self.proj, x, None)
                else:
                    ref = self.original(self.proj, x, self.weight, None)
                row = guarded(
                    ref,
                    [x, self.weight],
                    lambda out, h: s.impl.run(x, self.weight, out, h),
                )
            elif self.site == "moe_sum":
                x = torch.randn(
                    (m, self.topk, self.hidden_size),
                    device=s.device,
                    dtype=BF,
                    generator=gen,
                )
                ref = x.new_empty((m, self.hidden_size))
                self.original(x, ref)
                row = guarded(ref, [x], lambda out, h: s.impl.run(x, out, h))
            else:
                row = self.check_pages(gen, m)
            checks.append(row)
        return checks

    def check_pages(self, gen, m):
        s = self.s
        args, ref = pages(s.device, gen, m, self.scale)
        q, kv, tab, lens = args
        h = self.num_heads
        args = (
            q[:, :h],
            kv[:, : self.num_kv_heads].transpose(1, 2).contiguous().transpose(1, 2),
            tab,
            lens,
        )
        fault = torch.zeros_like(s.fault)
        row = guarded(
            ref[:, :h].contiguous(),
            args,
            lambda out, hits: s.impl.run(*args, out, hits, fault, self.scale),
        )
        require(not fault.any().item(), "unexpected page fault")
        if m == 8:
            tab[0, 0], tab[1, 0], tab[2, 0] = args[1].shape[0], -1, 0
            before = args[1].clone()
            s.impl.run(
                *args,
                torch.empty_like(ref[:, :h]),
                torch.zeros_like(s.hits),
                fault,
                self.scale,
            )
            require(
                torch.equal(before, args[1])
                and fault.tolist() == [1, 1, 1, 0, 0, 0, 0, 0],
                "invalid page guard",
            )
            row["invalid_pages_masked"] = 3
        return row
