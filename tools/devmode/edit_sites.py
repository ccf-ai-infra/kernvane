# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Guarded preflights and temporary instance-local compute bindings."""

import math
import os

import torch

from live_graph import SIZES, require
from vllm_compat import find_rms_norm

BF = torch.bfloat16
MISSING = object()


def guarded(ref, inputs, launch, *, tol=0.008, stamp=1):
    """Independent result, real destination redzones and read-only inputs."""
    before = [x.clone() for x in inputs]
    raw = ref.new_full((ref.numel() + 512,), -51.0)
    out = raw[256:-256].view_as(ref)
    out.fill_(float("nan"))
    hits = torch.zeros(1, device=out.device, dtype=torch.int32)
    launch(out, hits)
    require(
        hits.item() == stamp
        and (raw[:256] == -51).all().item()
        and (raw[-256:] == -51).all().item()
        and all(torch.equal(a, b) for a, b in zip(inputs, before, strict=True)),
        "input, redzone or witness modified",
    )
    delta = (out.float() - ref.float()).abs()
    rel = (delta.norm() / ref.float().norm().clamp_min(1e-8)).item()
    max_abs = delta.max().item()
    unequal = (out.view(torch.int16) != ref.contiguous().view(torch.int16)).sum().item()
    if not (
        math.isfinite(rel)
        and rel <= tol
        and max_abs <= 0.02 * ref.float().abs().max().item() + 1e-6
    ):
        raise ValueError(f"numeric veto: relative L2={rel}, max abs={max_abs}")
    return dict(
        m=ref.shape[0],
        elements=ref.numel(),
        unequal=unequal,
        rel_l2=rel,
        max_abs=max_abs,
    )


def pages(device, gen, m, scale):
    # Distinct nonzero physical pages, including the last page. Unused
    # entries are poison and must have no effect on the result.
    q = torch.randn((m, 32, 128), device=device, dtype=BF, generator=gen)
    kv = torch.randn(
        (149, 16, 8, 256), device=device, dtype=BF, generator=gen
    ).transpose(1, 2)
    kv[0].fill_(-51)
    lengths = {
        1: [129],
        2: [16, 17],
        4: [1, 15, 128, 256],
        8: [1, 15, 16, 17, 129, 136, 255, 256],
    }[m]
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    slots = torch.arange(m * 16, device=device, dtype=torch.int32).view(m, 16)
    table = (147 - slots * 41) % 148 + 1
    table = torch.where((slots % 16) * 16 < lens[:, None], table, 149)
    positions = torch.arange(256, device=device)
    live = positions[None, :] < lens[:, None]
    index = table[:, positions // 16].long()
    rows = kv[torch.where(live, index, 0), :, positions % 16, :].float()
    k, v = rows.chunk(2, -1)
    logits = torch.einsum("mgid,mtgd->mgit", q.float().view(m, 8, 4, 128), k) * scale
    probs = logits.masked_fill(~live[:, None, None, :], -torch.inf).softmax(-1)
    ref = (
        torch.einsum("mgit,mtgd->mgid", probs, v)
        .reshape(m, 32, 128)
        .contiguous()
        .to(BF)
    )
    return (q, kv, table, lens), ref


class Binding:
    """Replace one method on one instance, never its class. Restore inherited methods by deletion."""

    def __init__(self, worker, s, site):
        self.s = s
        self.site = site
        self.attr = "forward"
        self.weight = None
        self.seen = set()
        if site == "rms":
            self.target = find_rms_norm(
                worker.get_model(),
                site_path=os.getenv("KERNVANE_DEV_SITE_PATH"),
            )
            self.weight = self.target.weight
            self.eps = self.target.variance_epsilon
            require(
                self.weight.ndim == 1 and self.weight.shape[0] == 4096,
                f"unexpected RMS width: {tuple(self.weight.shape)}",
            )
            self.width = int(self.weight.shape[0])
        else:
            raise ValueError("unknown binding")
        if self.weight is not None:
            require(
                self.weight.dtype == BF and self.weight.is_contiguous(),
                "unexpected weight layout",
            )
        self.was = vars(self.target).get(self.attr, MISSING)
        self.original = getattr(self.target, self.attr)

    def install(self, active):
        if active:
            require(self.clean(), "already patched")
            setattr(self.target, self.attr, self.forward)
        else:
            require(getattr(self.target, self.attr) == self.forward, "binding changed")
            if self.was is MISSING:
                delattr(self.target, self.attr)
            else:
                setattr(self.target, self.attr, self.was)
            require(self.clean(), "binding not restored")

    def clean(self):
        return vars(self.target).get(self.attr, MISSING) is self.was

    def forward(self, *args, **kwargs):
        from vllm.v1.worker.gpu.cudagraph_utils import is_capturing_full_cudagraph

        if not is_capturing_full_cudagraph():
            return self.original(*args, **kwargs)
        require(len(args) == 1 and not kwargs, "expected first RMS without residual")
        x = args[0]
        require(
            x.ndim == 2
            and x.shape[0] in SIZES
            and x.shape[1] == self.width
            and x.dtype == BF
            and x.is_contiguous(),
            "unexpected X",
        )
        self.seen.add(x.shape[0])
        out = torch.empty_like(x)
        self.dense(x, out, self.s.hits)
        return out

    def dense(self, x, out, hits):
        self.s.impl.run(x, self.weight, self.eps, out, hits)

    def validate(self):
        s = self.s
        gen = torch.Generator(device=s.device).manual_seed(740)
        checks = []
        for m in SIZES:
            x = torch.randn((m, self.width), device=s.device, dtype=BF, generator=gen)
            checks.append(
                guarded(
                    self.original(x),
                    [x, self.weight],
                    lambda out, h: self.dense(x, out, h),
                )
            )
        return checks
