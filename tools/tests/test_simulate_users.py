# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and mock-SSE integration tests for tools/simulate_users.py."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "simulate_users.py"
_SPEC = importlib.util.spec_from_file_location("simulate_users_cli", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
sim_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["simulate_users_cli"] = sim_mod
_SPEC.loader.exec_module(sim_mod)


def test_four_persona_distribution_and_warm_seed_contracts() -> None:
    cfg = sim_mod.SimulatorConfig(
        users=200,
        mode="closed",
        seed=42,
        max_context_tokens=491520,
        abort_prob=0.60,
        shared_repo_prob=0.30,
        warm_seed=True,
        warm_seed_fraction=0.75,
        stochastic_ratio=0.30,
    )
    sessions = sim_mod.generate_synthetic_plan(cfg)
    assert len(sessions) == 200

    summary = sim_mod.summarize_plan(sessions, cfg)
    personas = summary["personas"]
    assert set(personas.keys()) == {
        "coding_agent",
        "ultra_long",
        "short_qa",
        "cold_burst_abort",
    }

    assert personas["coding_agent"]["share_pct"] == pytest.approx(45.0)
    assert personas["ultra_long"]["share_pct"] == pytest.approx(25.0)
    assert personas["short_qa"]["share_pct"] == pytest.approx(20.0)
    assert personas["cold_burst_abort"]["share_pct"] == pytest.approx(10.0)

    # Warm seed only marks coding_agent and ultra_long, never short_qa/cold_burst_abort
    assert personas["coding_agent"]["warm_seeded_sessions"] > 0
    assert personas["ultra_long"]["warm_seeded_sessions"] > 0
    assert personas["short_qa"]["warm_seeded_sessions"] == 0
    assert personas["cold_burst_abort"]["warm_seeded_sessions"] == 0

    stoch_count = sum(1 for s in sessions if s.turns[0].stochastic)
    assert 35 <= stoch_count <= 85

    for s in sessions:
        if s.persona == "coding_agent":
            assert 6 <= len(s.turns) <= 20
            assert 16384 <= s.turns[0].input_tokens <= 122880
            assert s.turns[-1].input_tokens <= 153600
            for t in s.turns[1:]:
                assert 0.5 <= t.pause_before_sec <= 5.0
                assert t.prefix_tokens / t.input_tokens >= 0.85
                assert 128 <= t.output_tokens <= 512
        elif s.persona == "ultra_long":
            assert 3 <= len(s.turns) <= 8
            assert 153600 <= s.turns[0].input_tokens <= 491520
            for t in s.turns[1:]:
                assert 15.0 <= t.pause_before_sec <= 60.0
        elif s.persona == "short_qa":
            assert 1 <= len(s.turns) <= 3
            assert 1024 <= s.turns[0].input_tokens <= 8192
            for t in s.turns:
                assert 64 <= t.output_tokens <= 256
            for t in s.turns[1:]:
                assert 3.0 <= t.pause_before_sec <= 15.0
        elif s.persona == "cold_burst_abort":
            assert 32768 <= s.turns[0].input_tokens <= 65536
            if s.turns[0].abort_after_tokens is not None:
                assert 20 <= s.turns[0].abort_after_tokens <= 50
                assert len(s.turns) == 1

    assert summary["planned_aborts"] > 0
    assert personas["coding_agent"]["shared_repo_sessions"] > 0


def test_deterministic_prefix_sharing_with_code_corpus() -> None:
    vocab = tuple(range(200, 1200))
    corpus_tokens = tuple(range(5000, 5600))  # monotonic contiguous code stream
    s1 = sim_mod.SessionPlan(
        session_id="agent_a",
        persona="coding_agent",
        start_offset_sec=0.0,
        shared_prefix_id="repo_00",
        shared_prefix_tokens=1024,
        turns=(
            sim_mod.TurnPlan(0, 2048, 0, 128, 0.0),
            sim_mod.TurnPlan(1, 2560, 2048, 128, 1.0),
        ),
    )
    s2 = sim_mod.SessionPlan(
        session_id="agent_b",
        persona="coding_agent",
        start_offset_sec=0.0,
        shared_prefix_id="repo_00",
        shared_prefix_tokens=1024,
        turns=(sim_mod.TurnPlan(0, 2048, 0, 128, 0.0),),
    )

    t0 = sim_mod.materialize_prompt_token_ids(
        s1, s1.turns[0], vocab, global_seed=7, corpus_tokens=corpus_tokens
    )
    t1 = sim_mod.materialize_prompt_token_ids(
        s1, s1.turns[1], vocab, global_seed=7, corpus_tokens=corpus_tokens
    )
    b0 = sim_mod.materialize_prompt_token_ids(
        s2, s2.turns[0], vocab, global_seed=7, corpus_tokens=corpus_tokens
    )

    assert len(t0) == 2048
    assert len(t1) == 2560
    assert t1[:2048] == t0
    assert b0[:1024] == t0[:1024]
    assert b0[1024:] != t0[1024:]
    # Inside each 256-token chunk after the 4-token salt, tokens come from corpus_tokens
    assert all(tok in corpus_tokens for tok in t0[4:256])


def test_jsonl_and_mooncake_trace_loading(tmp_path: Path) -> None:
    jpath = tmp_path / "trace.jsonl"
    jpath.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "session_id": "s1",
                        "turn_idx": 0,
                        "timestamp_ms": 1000,
                        "input_tokens": 4096,
                        "prefix_tokens": 0,
                        "output_tokens": 128,
                    }
                ),
                json.dumps(
                    {
                        "session_id": "s1",
                        "turn_idx": 1,
                        "timestamp_ms": 3500,
                        "input_tokens": 4608,
                        "prefix_tokens": 4096,
                        "output_tokens": 128,
                    }
                ),
                json.dumps(
                    {
                        "session_id": "s2",
                        "turn_idx": 0,
                        "timestamp_ms": 2000,
                        "input_tokens": 2048,
                        "prefix_tokens": 0,
                        "output_tokens": 64,
                        "aborted": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_j = sim_mod.SimulatorConfig(source="jsonl", trace_path=str(jpath))
    j_sessions = sim_mod.load_jsonl_sessions(cfg_j)
    assert len(j_sessions) == 2
    assert j_sessions[0].turns[1].pause_before_sec == pytest.approx(2.5)
    assert j_sessions[1].turns[0].abort_after_tokens == 32

    mpath = tmp_path / "mooncake.jsonl"
    mpath.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": 100,
                        "input_length": 1024,
                        "output_length": 64,
                        "hash_ids": [10, 11],
                    }
                ),
                json.dumps(
                    {
                        "timestamp": 600,
                        "input_length": 1536,
                        "output_length": 64,
                        "hash_ids": [10, 11, 99],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_m = sim_mod.SimulatorConfig(
        source="mooncake", trace_path=str(mpath), chunk_hash_size=512
    )
    m_sessions = sim_mod.load_mooncake_sessions(cfg_m)
    assert len(m_sessions) == 2
    assert m_sessions[1].turns[0].prefix_tokens == 1024
    vocab = tuple(range(100, 500))
    toks0 = sim_mod.materialize_prompt_token_ids(
        m_sessions[0], m_sessions[0].turns[0], vocab, 1
    )
    toks1 = sim_mod.materialize_prompt_token_ids(
        m_sessions[1], m_sessions[1].turns[0], vocab, 1
    )
    assert toks1[:1024] == toks0


def test_prometheus_drain_separation_telemetry_and_canary_drift() -> None:
    sample_a = """
vllm:prefix_cache_hits_total{engine="0"} 1000.0
vllm:prefix_cache_queries_total{engine="0"} 2000.0
vllm:external_prefix_cache_hits_total{engine="0"} 500.0
vllm:external_prefix_cache_queries_total{engine="0"} 1000.0
vllm:num_preemptions_total{engine="0"} 0.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 100.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 70.0
vllm:num_requests_running{engine="0"} 4.0
vllm:num_requests_waiting{engine="0"} 0.0
vllm:kv_cache_usage_perc{engine="0"} 0.35
"""
    sample_b = """
vllm:prefix_cache_hits_total{engine="0"} 9000.0
vllm:prefix_cache_queries_total{engine="0"} 12000.0
vllm:external_prefix_cache_hits_total{engine="0"} 7500.0
vllm:external_prefix_cache_queries_total{engine="0"} 11000.0
vllm:num_preemptions_total{engine="0"} 1.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 1100.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 820.0
vllm:num_requests_running{engine="0"} 12.0
vllm:num_requests_waiting{engine="0"} 2.0
vllm:kv_cache_usage_perc{engine="0"} 0.78
"""
    m0 = sim_mod.parse_prometheus_metrics(sample_a, 0.0)
    m1 = sim_mod.parse_prometheus_metrics(sample_b, 120.0)

    mx_text = """
| 0 MetaX C550 | 0 Off | 0000:03:00.0 | 82% Disabled |
| 320W / 450W  | 61C P0 | 58120/65536 MiB | Available |
| 1 MetaX C550 | 1 Off | 0000:24:00.0 | 78% Disabled |
| 310W / 450W  | 64C P0 | 59000/65536 MiB | Not Available |
"""
    meminfo = "MemTotal:       524288000 kB\nMemAvailable:   419430400 kB\n"
    g0 = sim_mod.parse_mx_smi_and_meminfo(mx_text, meminfo, 10.0)
    assert g0.gpu_count == 2
    assert g0.max_gpu_mem_mib == 59000
    assert g0.max_gpu_temp_c == 64
    assert g0.avg_gpu_util_pct == pytest.approx(80.0)
    assert g0.any_gpu_unavailable is True
    assert g0.host_ram_used_gb == pytest.approx(100.0)

    recs = [
        # Warm seed turn (must be excluded from scored metrics!)
        sim_mod.TurnRecord(
            "s0",
            "coding_agent",
            0,
            "cold_prefill",
            "warm_seed",
            16384,
            0,
            16384,
            1,
            16384,
            1,
            "ok",
            0.0,
            2.0,
            2000.0,
            None,
            None,
            None,
            1,
            False,
            3230.0,
            20.0,
        ),
        # Early scored window (t=10s)
        sim_mod.TurnRecord(
            "s0",
            "coding_agent",
            1,
            "warm_incremental_le_2k",
            "scored",
            4096,
            3840,
            256,
            64,
            4096,
            64,
            "ok",
            5.0,
            10.0,
            120.0,
            10.0,
            15.0,
            100.0,
            2,
            True,
            500.0,
            20.0,
        ),
        # Late scored window (t=90s): degraded 1.8x TPOT
        sim_mod.TurnRecord(
            "s1",
            "coding_agent",
            1,
            "warm_incremental_le_2k",
            "scored",
            4096,
            3840,
            256,
            64,
            4096,
            64,
            "ok",
            85.0,
            90.0,
            150.0,
            18.0,
            40.0,
            55.5,
            8,
            True,
            500.0,
            20.0,
        ),
        # Drain turn (completed after duration=120s)
        sim_mod.TurnRecord(
            "s2",
            "ultra_long",
            0,
            "long_ctx_ge_128k",
            "drain",
            200000,
            0,
            200000,
            128,
            200000,
            128,
            "ok",
            115.0,
            180.0,
            40000.0,
            90.0,
            1200.0,
            11.1,
            4,
            False,
            33833.0,
            20.0,
        ),
    ]
    canaries = [
        sim_mod.CanaryProbeResult(
            0.0, "baseline", "ok", "aaaaaaaaaaaa", True, True, 50.0, 32
        ),
        sim_mod.CanaryProbeResult(
            60.0, "load", "ok", "aaaaaaaaaaaa", True, True, 65.0, 32
        ),
        sim_mod.CanaryProbeResult(
            120.0, "post", "ok", "bbbbbbbbbbbb", False, False, 70.0, 32
        ),
    ]
    cfg = sim_mod.SimulatorConfig(duration_sec=120.0, window_sec=60.0)
    rep = sim_mod.compute_report(
        recs, [m0, m1], 180.0, cfg, canaries=canaries, gpu_telemetry=[g0]
    )
    # Only the 2 scored records count toward overall primary Goodput & scored_window_sec
    assert rep["overall"]["total"] == 2
    assert rep["overall"]["goodput_pct"] == 100.0
    assert rep["overall"]["drain_requests"] == 1
    assert rep["overall"]["drain_sec"] == pytest.approx(60.0)
    assert rep["degradation"]["status"] == "DEGRADED"
    assert rep["degradation"]["tpot_late_over_early"] == pytest.approx(1.8)
    assert rep["accuracy_canary"]["status"] == "DRIFT_DETECTED"
    assert rep["accuracy_canary"]["answer_passed"] == 1
    assert rep["accuracy_canary"]["answer_wrong"] == 1
    assert rep["accuracy_canary"]["probe_errors"] == 0
    assert rep["accuracy_canary"]["post_bit_exact"] is False

    # Timeout-only load probes must report TIMEOUT_UNDER_LOAD, not DRIFT_DETECTED
    timeout_canaries = [
        sim_mod.CanaryProbeResult(
            0.0, "baseline", "ok", "aaaaaaaaaaaa", True, True, 50.0, 20
        ),
        sim_mod.CanaryProbeResult(
            60.0, "load", "error", "e3b0c44298fc", False, False, None, 0, "", "Timeout"
        ),
        sim_mod.CanaryProbeResult(
            120.0, "post", "ok", "aaaaaaaaaaaa", True, True, 55.0, 20
        ),
    ]
    rep_to = sim_mod.compute_report(
        recs, [m0, m1], 180.0, cfg, canaries=timeout_canaries, gpu_telemetry=[g0]
    )
    assert rep_to["accuracy_canary"]["status"] == "TIMEOUT_UNDER_LOAD"
    assert rep_to["accuracy_canary"]["answer_wrong"] == 0
    assert rep_to["accuracy_canary"]["probe_errors"] == 1
    assert rep_to["accuracy_canary"]["post_bit_exact"] is True
    assert rep["gpu_telemetry"]["any_gpu_unavailable"] is True
    assert rep["prometheus"]["prefix_cache_hit_rate_pct"] == pytest.approx(80.0)
    assert rep["prometheus"]["external_prefix_cache_hit_rate_pct"] == pytest.approx(
        70.0
    )


def test_dry_run_cli_with_warm_seed(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry"
    rc = sim_mod.main(
        [
            "--dry-run",
            "--users",
            "20",
            "--mode",
            "closed",
            "--warm-seed",
            "--corpus-mode",
            "code",
            "--seed",
            "123",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "plan.json").is_file()
    summary = json.loads((out_dir / "plan_summary.json").read_text(encoding="utf-8"))
    assert summary["warm_seed"] is True
    assert summary["warm_seeded_sessions"] > 0


def test_end_to_end_mock_sse_warm_seed_canary_stochastic_and_abort(
    tmp_path: Path,
) -> None:
    pytest.importorskip("aiohttp")
    from aiohttp import web

    seen_reqs: list[dict] = []

    async def handle_models(_req):
        return web.json_response({"data": [{"id": "mock-sage21"}]})

    async def handle_tokenize(_req):
        return web.json_response({"tokens": list(range(100, 300))})

    async def handle_metrics(_req):
        txt = (
            'vllm:prefix_cache_hits_total{engine="0"} 500\n'
            'vllm:prefix_cache_queries_total{engine="0"} 1000\n'
            'vllm:num_preemptions_total{engine="0"} 0\n'
            'vllm:num_requests_running{engine="0"} 2\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.42\n'
        )
        return web.Response(text=txt)

    async def handle_completions(req):
        body = await req.json()
        seen_reqs.append(body)
        prompt = body["prompt"]
        max_tokens = int(body["max_tokens"])
        is_canary = isinstance(prompt, str) and "37 * 43" in prompt

        resp = web.StreamResponse(
            status=200, headers={"Content-Type": "text/event-stream"}
        )
        await resp.prepare(req)
        try:
            n_out = 4 if is_canary else max_tokens
            for i in range(n_out):
                txt = ("1591 " if i == 3 else f"c{i} ") if is_canary else f"t{i} "
                await resp.write(
                    f"data: {json.dumps({'choices': [{'text': txt, 'index': 0}]})}\n\n".encode()
                )
                await asyncio.sleep(0.001)
            final = {
                "choices": [],
                "usage": {
                    "prompt_tokens": len(prompt) if isinstance(prompt, list) else 24,
                    "completion_tokens": n_out,
                },
            }
            await resp.write(f"data: {json.dumps(final)}\n\n".encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    async def _run() -> dict:
        app = web.Application()
        app.router.add_get("/v1/models", handle_models)
        app.router.add_post("/tokenize", handle_tokenize)
        app.router.add_get("/metrics", handle_metrics)
        app.router.add_post("/v1/completions", handle_completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        sessions = [
            sim_mod.SessionPlan(
                session_id="coding_warm",
                persona="coding_agent",
                start_offset_sec=0.0,
                warm_seed=True,
                turns=(
                    sim_mod.TurnPlan(0, 512, 0, 12, 0.0, stochastic=True),
                    sim_mod.TurnPlan(1, 640, 512, 12, 0.01, stochastic=True),
                ),
            ),
            sim_mod.SessionPlan(
                session_id="abort_0",
                persona="cold_burst_abort",
                start_offset_sec=0.0,
                turns=(sim_mod.TurnPlan(0, 768, 0, 40, 0.0, abort_after_tokens=8),),
            ),
        ]
        cfg = sim_mod.SimulatorConfig(
            base_url=f"http://127.0.0.1:{port}",
            source="jsonl",
            mode="closed",
            duration_sec=0.0,
            warm_seed=True,
            corpus_mode="code",
            accuracy_probe_interval_sec=0.5,
            metrics_interval_sec=0.2,
            output_dir=str(tmp_path / "live_out"),
        )
        try:
            sim = sim_mod.MultiUserSimulator(cfg, sessions)
            report = await sim.run()
            sim_mod.write_artifacts(
                Path(cfg.output_dir),
                sessions,
                sim.records,
                sim.metrics,
                report,
                canaries=sim.canaries,
                telemetry=sim.telemetry,
            )
            return report
        finally:
            await runner.cleanup()

    report = asyncio.run(_run())
    assert report["model"] == "mock-sage21"
    assert report["corpus_tokens_used"] == 200
    assert report["warm_seed"]["enabled"] is True
    assert report["warm_seed"]["seeded_sessions"] == 1
    assert report["warm_seed"]["seeded_tokens"] == 512
    assert report["overall"]["ok"] == 1
    assert report["overall"]["aborted"] == 1
    assert report["accuracy_canary"]["status"] == "PASS"
    assert report["accuracy_canary"]["checks"] >= 1

    # Verify warm-seed used max_tokens=1 + greedy, Turn 1 reused exact 512 prefix + stochastic top_p
    token_reqs = [r for r in seen_reqs if isinstance(r["prompt"], list)]
    seed_req = next(r for r in token_reqs if len(r["prompt"]) == 512)
    t1_req = next(r for r in token_reqs if len(r["prompt"]) == 640)
    assert seed_req["max_tokens"] == 1
    assert seed_req["temperature"] == 0.0
    assert t1_req["prompt"][:512] == seed_req["prompt"]
    assert t1_req["temperature"] == pytest.approx(0.7)
    assert t1_req["top_p"] == pytest.approx(0.95)

    out_dir = tmp_path / "live_out"
    for fname in (
        "plan.json",
        "requests.jsonl",
        "metrics.jsonl",
        "windows.jsonl",
        "canaries.jsonl",
        "summary.json",
    ):
        assert (out_dir / fname).is_file()


def test_recovery_probe_baseline_diff_and_release_gate() -> None:
    cfg = sim_mod.SimulatorConfig(
        recovery_probe=True,
        recovery_max_drift_pct=10.0,
        recovery_max_idle_kv_pct=0.5,
        max_preemptions=0,
        max_error_rate_pct=0.0,
    )
    pre = {
        "status": "ok",
        "short_decode_tok_s": 180.0,
        "prefill_tok_s": 10000.0,
        "idle_kv_cache_usage_pct": 0.0,
        "any_gpu_unavailable": False,
    }
    post_ok = {
        "status": "ok",
        "short_decode_tok_s": 175.0,
        "prefill_tok_s": 9800.0,
        "idle_kv_cache_usage_pct": 0.0,
        "any_gpu_unavailable": False,
    }
    rec_ok = sim_mod.summarize_recovery_probe(pre, post_ok, cfg)
    assert rec_ok["status"] == "PASS"
    assert rec_ok["kv_leaked"] is False

    post_leak = dict(post_ok, idle_kv_cache_usage_pct=3.5)
    rec_leak = sim_mod.summarize_recovery_probe(pre, post_leak, cfg)
    assert rec_leak["status"] == "KV_LEAK_DETECTED"
    assert rec_leak["kv_leaked"] is True

    post_slow = dict(post_ok, short_decode_tok_s=140.0)
    rec_slow = sim_mod.summarize_recovery_probe(pre, post_slow, cfg)
    assert rec_slow["status"] == "RECOVERY_DEGRADED"

    baseline = {
        "overall": {
            "scored_output_tok_s": 100.0,
            "ttft_p95_ms": 500.0,
            "tpot_p50_ms": 10.0,
        },
        "recovery_probe": {
            "pre": {"short_decode_tok_s": 180.0, "prefill_tok_s": 10000.0}
        },
        "prometheus": {"spec_decode_acceptance_rate_pct": 88.0},
    }
    cur_regressed = {
        "overall": {
            "ok": 10,
            "errors": 0,
            "scored_output_tok_s": 85.0,
            "ttft_p95_ms": 510.0,
            "tpot_p50_ms": 12.0,
        },
        "recovery_probe": rec_ok,
        "prometheus": {"preemptions_delta": 0, "spec_decode_acceptance_rate_pct": 88.0},
        "accuracy_canary": {"status": "PASS"},
        "gpu_telemetry": {"any_gpu_unavailable": False},
    }
    diff = sim_mod.compare_with_baseline(
        cur_regressed, baseline, max_regression_pct=8.0, baseline_path="golden.json"
    )
    assert diff["status"] == "REGRESSION_DETECTED"
    reg_names = {r["metric"] for r in diff["regressions"]}
    assert "overall.scored_output_tok_s" in reg_names
    assert "overall.tpot_p50_ms" in reg_names

    cur_regressed["baseline_diff"] = diff
    gate = sim_mod.evaluate_release_gate(cur_regressed, cfg)
    assert gate["status"] == "FAIL"
    assert any("baseline_regressions" in f for f in gate["failures"])
