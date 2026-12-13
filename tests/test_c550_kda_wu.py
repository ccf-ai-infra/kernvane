# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression checks for C550 varlen KDA W/U config selection."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def prune():
    # Load the actual guard without requiring a GPU or importing the runtime.
    src = Path(__file__).resolve().parents[1] / (
        "vllm_metax/models/glm5next/metax/ops/third_party/kda/kernels.py"
    )
    tree = ast.parse(src.read_text())
    guard = next(
        n for n in tree.body if getattr(n, "name", "") == "_prune_kda_wu_configs"
    )
    kernel = next(
        n for n in tree.body if getattr(n, "name", "") == "recompute_w_u_fwd_kernel"
    )
    tune = next(
        d for d in kernel.decorator_list if ast.unparse(d.func) == "triton.autotune"
    )
    opts = {k.arg: k.value for k in tune.keywords}
    ns = {
        "torch": torch,
        "triton": SimpleNamespace(Config=lambda _, **kw: SimpleNamespace(**kw)),
    }
    exec(compile(ast.Module([guard], type_ignores=[]), str(src), "exec"), ns)
    cfgs = eval(compile(ast.Expression(opts["configs"]), str(src), "eval"), ns)
    hooks = eval(
        compile(ast.Expression(opts["prune_configs_by"]), str(src), "eval"), ns
    )
    return cfgs, hooks["early_config_prune"]


@pytest.mark.parametrize("heads", [4, 8, 16])
@pytest.mark.parametrize("is_varlen", [True, False])
@pytest.mark.parametrize("length", [64, 13604, 14790, 15040, 16384])
def test_c550_wu_warmup_and_long_context(monkeypatch, prune, heads, is_varlen, length):
    configs, select = prune
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "MetaX C550")
    args = dict(
        H=heads,
        K=128,
        V=128,
        BT=64,
        BK=64,
        BV=64,
        IS_VARLEN=is_varlen,
        T=length,
        k=SimpleNamespace(dtype=torch.bfloat16, device=0),
    )
    chosen = select(configs, {}, **args)
    assert [(c.num_warps, c.num_stages) for c in chosen] == [(4, 2), (4, 3)]
    for key, value in [
        ("BT", 32),
        ("K", 64),
        ("V", 64),
        ("k", SimpleNamespace(dtype=torch.float16, device=0)),
    ]:
        assert select(configs, {**args, key: value}) is configs
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "MetaX C600")
    assert select(configs, args) is configs
