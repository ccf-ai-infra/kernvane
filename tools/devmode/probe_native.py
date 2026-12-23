# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Standalone device and recapture smoke checks, not throughput measurements."""

import os
from pathlib import Path
import torch
from edit_sites import guarded
from native_artifacts import (
    SOURCE,
    NativeCompiler,
    NativeObjects,
    TARGET,
    revision,
    sha,
    variant,
)


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("missing negative control")


@torch.inference_mode()
def main():
    template = SOURCE.read_text()
    assert SOURCE.parent == Path(os.environ["LAB"]) / "smoke"
    eps = 1e-6
    cc = NativeCompiler(dict(target=TARGET, eps=eps))
    print(cc.warm())
    torch.manual_seed(1729)
    devices = [torch.device("cuda", i) for i in range(2)]
    caches = []
    try:
        for rank, device in enumerate(devices):
            with torch.cuda.device(device):
                print("DEVICE", torch.cuda.get_device_name(), flush=True)
                cache = NativeObjects(device, 8, 64, eps)
                caches.append(cache)
                stream = torch.cuda.Stream(device=device)
                for i in (1, 2, 3, 4, 1):
                    src = variant(template, i)
                    SOURCE.write_text(src)
                    key = sha(src.encode())
                    build = cc.prepare(key)
                    t = build["ticket"]
                    if i == 1:
                        reject(lambda: cache.module(key, dict(t, binary="0" * 64), []))
                    obj = cache.module(key, t, [])
                    assert cache.handles[key][1].kv_revision_v1() == revision(key)
                    w = torch.randn(4096, device=device, dtype=torch.bfloat16)
                    checks = []
                    for n in (1, 2, 4, 8):
                        x = torch.randn(n, 4096, device=device, dtype=torch.bfloat16)

                        def ref():
                            f = x.float()
                            return (
                                f
                                * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)
                                * w.float()
                            ).bfloat16()

                        checks.append(
                            guarded(
                                ref(), [x, w], lambda o, h: obj.run(x, w, eps, o, h)
                            )
                        )
                        assert cache.witness.item() == revision(key)
                    out = torch.empty_like(x)
                    hits = torch.zeros(1, device=device, dtype=torch.int32)
                    reject(lambda: obj.run(x[:3], w, eps, out[:3], hits))
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        obj.run(x, w, eps, out, hits)
                    hits.zero_()
                    cache.witness.zero_()
                    for _ in range(3):
                        x.normal_()
                        graph.replay()
                        torch.testing.assert_close(out, ref(), rtol=0.01, atol=1e-6)
                    assert hits.item() == 3 and cache.witness.item() == revision(key)
                    torch.cuda.synchronize()
                    del graph
                    print(
                        "SMOKE",
                        rank,
                        i,
                        build["elapsed"],
                        cache.loads,
                        [c["unequal"] for c in checks],
                        flush=True,
                    )
                assert cache.loads == 4
        print("PASS native smoke")
    finally:
        SOURCE.write_text(template)


if __name__ == "__main__":
    main()
