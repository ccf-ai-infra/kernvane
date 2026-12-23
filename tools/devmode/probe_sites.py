# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Standalone local ABI / redzone tests on one and two devices, no distributed group."""

import torch
from types import SimpleNamespace
from edit_sites import BF, guarded
from native_artifacts import (
    NativeCompiler,
    NativeObjects,
    TARGET,
    source_for,
    variant,
    sha,
    revision,
    EXTRA_SITES,
)
from native_sites import LocalCompute


@torch.inference_mode()
def main():
    spec = dict(target=TARGET, eps=1e-6)
    cc = NativeCompiler(spec)
    print(cc.warm())
    torch.manual_seed(712)
    caches = []
    for i in range(2):
        with torch.cuda.device(i):
            caches.append(NativeObjects(torch.device("cuda", i), 8, 64, 1e-6))
    for site in EXTRA_SITES:
        src = source_for(site)
        template = src.read_text()
        try:
            for v in (1, 4):
                src.write_text(variant(template, v))
                key = sha(src.read_bytes())
                build = cc.prepare(key, site)
                print("BUILD", site, v, build["elapsed"])
                for i, cache in enumerate(caches):
                    with torch.cuda.device(i):
                        dev = cache.device
                        obj = cache.module(key, build["ticket"], [])
                        state = SimpleNamespace(
                            device=dev,
                            impl=obj,
                            hits=torch.zeros(1, dtype=torch.int32, device=dev),
                            fault=torch.zeros(8, dtype=torch.int32, device=dev),
                        )
                        tp = 4 if i == 0 else 8
                        test = LocalCompute.__new__(LocalCompute)
                        test.s = state
                        test.site = site
                        test.tp = tp
                        test.scale = 128**-0.5
                        if site == "gemm":
                            test.weight = torch.randn(
                                (4096, 4096 // tp), device=dev, dtype=BF
                            )
                            test.proj = None
                            test.original = lambda layer, x, w, bias: x @ w.T
                        elif site == "moe_sum":
                            test.original = lambda x, out: out.copy_(
                                x.float().sum(1).bfloat16()
                            )
                        rows = test.validate()
                        assert cache.witness.item() == revision(key)
                        print("PARITY", site, i, v, rows)
                        # Capture an isolated representative launch on a side stream.
                        if site == "attn":
                            from edit_sites import pages

                            (q, kv, tab, lens), ref = pages(
                                dev,
                                torch.Generator(device=dev).manual_seed(19),
                                8,
                                test.scale,
                            )
                            h = 32 // tp
                            ref = ref[:, :h].contiguous()
                            args = (
                                q[:, :h],
                                kv[:, : h // 4]
                                .transpose(1, 2)
                                .contiguous()
                                .transpose(1, 2),
                                tab,
                                lens,
                            )
                            tail = (state.fault, test.scale)
                        elif site == "gemm":
                            x = torch.randn((8, 4096 // tp), device=dev, dtype=BF)
                            args = (x, test.weight)
                            ref = x @ test.weight.T
                            tail = ()
                        else:
                            x = torch.randn((8, 8, 2048), device=dev, dtype=BF)
                            args = (x,)
                            ref = x.float().sum(1).bfloat16()
                            tail = ()
                        out = torch.empty_like(ref)
                        torch.cuda.synchronize()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=torch.cuda.Stream(device=dev)):
                            obj.run(*args, out, state.hits, *tail)
                        cache.witness.zero_()
                        state.hits.zero_()
                        for _ in range(3):
                            out.fill_(float("nan"))
                            g.replay()
                            assert (
                                out.float() - ref.float()
                            ).norm().item() / ref.float().norm().item() < 0.008
                        assert (
                            not state.fault.any().item()
                            and state.hits.item() == 3
                            and cache.witness.item() == revision(key)
                        )
                        del g
        finally:
            src.write_text(template)
    print("PASS probes")


if __name__ == "__main__":
    main()
