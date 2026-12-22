# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Fixed short-model workload and worker configuration."""

import time

BATCHES = (1, 2, 4, 8)
INPUT_LEN = 128


def same_model(before, after):
    return (
        all(
            before[k] == after[k]
            for k in ("storage", "pid", "n_params", "signature", "kv_shape")
        )
        and after["locked"]
    )


def run_batch(llm, prompts, steps):
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=0, ignore_eos=True, max_tokens=steps + 1, detokenize=False
    )
    n = len(prompts)
    # enqueue() returns internal IDs; RequestOutput exposes external IDs.
    keys = [tuple(prompt["prompt_token_ids"]) for prompt in prompts]
    if len(set(keys)) != n or any(len(k) != INPUT_LEN for k in keys):
        raise ValueError("require distinct fixed-length prompts")
    llm.enqueue(prompts, sp, use_tqdm=False)
    engine = llm.llm_engine
    ticks = [time.perf_counter_ns()]
    results = []
    while engine.has_unfinished_requests():
        results.extend(engine.step())
        ticks.append(time.perf_counter_ns())
        if len(ticks) > steps + 2:
            raise RuntimeError("expected one prefill step")
    out = {tuple(r.prompt_token_ids): r for r in results}
    if (
        len(ticks) != steps + 2
        or len(results) != n
        or set(out) != set(keys)
        or any(
            len(o.prompt_token_ids) != INPUT_LEN
            or len(o.outputs[0].token_ids) != steps + 1
            for o in results
        )
    ):
        raise RuntimeError("unexpected batch, token budget or scheduler split")
    tokens = [list(out[i].outputs[0].token_ids) for i in keys]
    first = (ticks[1] - ticks[0]) * 1e-9
    decode = (ticks[-1] - ticks[1]) * 1e-9
    return dict(
        n=n,
        tokens=tokens,
        step_ns=[b - a for a, b in zip(ticks, ticks[1:])],
        first_ms=first * 1e3,
        prefill_tps=n * INPUT_LEN / first,
        decode_tps=n * steps / decode,
        tpot_ms=decode * 1e3 / steps,
        e2e_tps=n * (steps + 1) / (first + decode),
    )


def fixed_prompts(llm):
    tokenizer = llm.get_tokenizer()
    text = "def count_items(items):\n    totals = {}\n    for item in items:\n        totals[item] = totals.get(item, 0) + 1\n    return totals\n"
    prefix = tokenizer.encode(text * 8, add_special_tokens=False)
    return [dict(prompt_token_ids=prefix[i : i + INPUT_LEN]) for i in range(8)]


def engine_options(model, tp):
    from live_graph import SIZES

    return dict(
        model=model,
        tensor_parallel_size=tp,
        dtype="bfloat16",
        worker_extension_cls="tp_worker.TPWorker",
        distributed_executor_backend="mp",
        max_model_len=256,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        kv_cache_memory_bytes=256 * 2**20,
        seed=1729,
        disable_log_stats=True,
        enforce_eager=False,
        enable_prefix_caching=False,
        disable_custom_all_reduce=True,
        async_scheduling=False,
        load_format="safetensors",
        compilation_config=dict(
            mode=0,
            cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=list(SIZES),
            cudagraph_num_of_warmups=1,
        ),
    )
