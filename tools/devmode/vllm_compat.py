# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Version- and model-variant-agnostic discovery helpers for devmode probes.

All site resolution uses structural / capability contracts (duck-typing on
parameters, buffers, and public interfaces) rather than hardcoding model types
(e.g. ``qwen3``), backend variant class names (e.g. ``MacaSiluAndMul``,
``FlashAttentionImpl``, ``TritonExperts``), or removed vLLM runner flags.
"""

from __future__ import annotations

from typing import Any


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def has_cudagraph_runner(worker: Any) -> bool:
    """True when the worker owns a V2-style runner with a CudaGraphManager.

    vLLM v0.35+ removed ``Worker.use_v2_model_runner`` once V2 became the sole
    runner; check both the legacy flag (if present) and the runner capability.
    """
    runner = getattr(worker, "model_runner", None)
    return bool(
        getattr(worker, "use_v2_model_runner", True)
        and runner is not None
        and hasattr(runner, "cudagraph_manager")
    )


def check_model_mode_invariants(worker: Any) -> None:
    """Verify runtime graph/isolation invariants without hardcoding model_type."""
    c = worker.vllm_config
    p = c.parallel_config
    r = worker.model_runner
    _require(
        has_cudagraph_runner(worker)
        and int(c.compilation_config.mode) == 0
        and c.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
        and not c.cache_config.enable_prefix_caching
        and c.speculative_config is None
        and not c.lora_config
        and not c.kv_transfer_config
        and not p.enable_dbo
        and p.world_size == p.tensor_parallel_size
        and p.data_parallel_size == 1
        and not r.model_state.supports_mm_inputs,
        "requires isolated V2 TP FULL_DECODE_ONLY without APC/spec/LoRA/PD/DBO",
    )
    _require(
        r.execute_model_state is None
        and not r.block_tables.redirect_writes_to_null_block,
        "runner has an outstanding step or redirected writes",
    )


def _resolve_submodule(model: Any, site_path: str | None) -> Any | None:
    if not site_path:
        return None
    return model.get_submodule(site_path)


def find_first_layer(model: Any) -> Any:
    """Return layer 0 from common transformer hierarchies without hardcoding one."""
    for attr in ("model", "transformer", "language_model"):
        container = getattr(model, attr, None)
        if container is None:
            continue
        layers = getattr(container, "layers", None)
        if layers is not None and len(layers) > 0:
            return layers[0]
        inner = getattr(container, "model", None)
        if inner is not None:
            inner_layers = getattr(inner, "layers", None)
            if inner_layers is not None and len(inner_layers) > 0:
                return inner_layers[0]
    layers = getattr(model, "layers", None)
    if layers is not None and len(layers) > 0:
        return layers[0]
    for _, mod in model.named_modules():
        if hasattr(mod, "input_layernorm") or (
            hasattr(mod, "self_attn") and hasattr(mod, "mlp")
        ):
            return mod
    raise RuntimeError("could not locate transformer layer 0")


def _is_rms_norm_module(mod: Any) -> bool:
    return (
        mod is not None
        and hasattr(mod, "weight")
        and getattr(mod, "weight", None) is not None
        and hasattr(mod, "variance_epsilon")
        and callable(getattr(mod, "forward", None))
    )


def find_rms_norm(model: Any, site_path: str | None = None) -> Any:
    """Locate a layer-0 RMSNorm module by structural contract."""
    explicit = _resolve_submodule(model, site_path)
    if explicit is not None:
        _require(_is_rms_norm_module(explicit), f"invalid RMSNorm site: {site_path}")
        return explicit
    try:
        layer = find_first_layer(model)
        cand = getattr(layer, "input_layernorm", None)
        if _is_rms_norm_module(cand):
            return cand
    except RuntimeError:
        pass
    for _, mod in model.named_modules():
        if _is_rms_norm_module(mod):
            return mod
    raise RuntimeError("could not locate an RMSNorm module")


def _is_stateless_activation(mod: Any) -> bool:
    if mod is None or not callable(getattr(mod, "forward", None)):
        return False
    params_fn = getattr(mod, "parameters", None)
    buffers_fn = getattr(mod, "buffers", None)
    if callable(params_fn) and list(params_fn()):
        return False
    if callable(buffers_fn) and list(buffers_fn()):
        return False
    return True


def find_mlp_target(
    model: Any, *, moe: bool = False, site_path: str | None = None
) -> tuple[Any, Any]:
    """Locate ``(block, base_target)`` for dense activation or MoE experts."""
    explicit = _resolve_submodule(model, site_path)
    candidates = [explicit] if explicit is not None else []
    if not candidates:
        try:
            layer = find_first_layer(model)
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                candidates.append(mlp)
        except RuntimeError:
            pass
        candidates.extend(mod for _, mod in model.named_modules())

    for mod in candidates:
        if mod is None:
            continue
        if moe:
            experts = getattr(mod, "experts", None)
            if experts is not None:
                return mod, experts
        else:
            act = getattr(mod, "act_fn", None)
            if _is_stateless_activation(act):
                return mod, act

    kind = "MoE block with .experts" if moe else "MLP block with stateless .act_fn"
    raise RuntimeError(f"could not locate {kind}")


def _is_local_linear_projection(mod: Any) -> bool:
    if mod is None:
        return False
    weight = getattr(mod, "weight", None)
    qmethod = getattr(mod, "quant_method", None)
    if weight is None or qmethod is None:
        return False
    return callable(getattr(qmethod, "apply", None)) or callable(
        getattr(qmethod, "_gemm_impl", None)
    )


def find_local_gemm(model: Any, site_path: str | None = None) -> tuple[Any, Any, str]:
    """Locate ``(proj, quant_method, hook_attr)`` for a local BF16 projection.

    Prefers the public ``LinearMethodBase.apply`` contract; falls back to
    ``_gemm_impl`` only when a custom linear method omits ``apply``.
    """
    explicit = _resolve_submodule(model, site_path)
    proj = None
    if explicit is not None:
        _require(
            _is_local_linear_projection(explicit),
            f"invalid linear projection site: {site_path}",
        )
        proj = explicit
    else:
        layer = find_first_layer(model)
        self_attn = getattr(layer, "self_attn", None)
        for name in ("o_proj", "out_proj", "wo"):
            cand = getattr(self_attn, name, None)
            if _is_local_linear_projection(cand):
                proj = cand
                break
        if proj is None:
            for _, mod in layer.named_modules():
                if _is_local_linear_projection(mod):
                    proj = mod
                    break
    _require(proj is not None, "could not locate a local linear projection")
    qmethod = proj.quant_method
    attr = "apply" if callable(getattr(qmethod, "apply", None)) else "_gemm_impl"
    return proj, qmethod, attr


_ATTN_IMPL_ATTRS = (
    "scale",
    "num_heads",
    "num_kv_heads",
    "head_size",
    "dcp_world_size",
    "alibi_slopes",
    "sliding_window",
    "logits_soft_cap",
)


def _is_paged_attention_layer(mod: Any) -> bool:
    impl = getattr(mod, "impl", None)
    if impl is None or not callable(getattr(impl, "forward", None)):
        return False
    return all(hasattr(impl, attr) for attr in _ATTN_IMPL_ATTRS)


def find_attention(model: Any, site_path: str | None = None) -> tuple[Any, Any]:
    """Locate ``(attn_layer, attn_impl)`` by decode-attention capability."""
    explicit = _resolve_submodule(model, site_path)
    if explicit is not None:
        _require(
            _is_paged_attention_layer(explicit),
            f"invalid attention site: {site_path}",
        )
        return explicit, explicit.impl
    layer = find_first_layer(model)
    self_attn = getattr(layer, "self_attn", None)
    cand = getattr(self_attn, "attn", None)
    if _is_paged_attention_layer(cand):
        return cand, cand.impl
    for _, mod in layer.named_modules():
        if _is_paged_attention_layer(mod):
            return mod, mod.impl
    raise RuntimeError("could not locate a compatible attention layer")


def _unwrap_moe_sum_target(obj: Any) -> Any | None:
    """Walk an experts wrapper to the object owning ``moe_sum``."""
    queue: list[Any] = [obj]
    seen: set[int] = set()
    while queue:
        cur = queue.pop(0)
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if callable(getattr(cur, "moe_sum", None)):
            return cur
        for attr in ("routed_experts", "quant_method", "moe_kernel", "fused_experts"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen:
                queue.append(nxt)
    return None


def find_moe_sum_target(model: Any, site_path: str | None = None) -> tuple[Any, Any]:
    """Locate ``(mlp_block, moe_sum_owner)`` without checking variant class names."""
    block, experts = find_mlp_target(model, moe=True, site_path=site_path)
    target = _unwrap_moe_sum_target(experts)
    _require(target is not None, "could not locate a routed experts moe_sum owner")
    return block, target
