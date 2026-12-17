# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and mock end-to-end tests for tools/release_corner_suite.py."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

_SUITE_PATH = Path(__file__).resolve().parent.parent / "release_corner_suite.py"
_SPEC = importlib.util.spec_from_file_location("release_corner_suite", _SUITE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
suite_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["release_corner_suite"] = suite_mod
_SPEC.loader.exec_module(suite_mod)


def test_parse_suites_and_dry_run_plan(tmp_path: Path) -> None:
    assert suite_mod.parse_suites("all") == suite_mod.ALL_SUITES
    assert suite_mod.parse_suites("length, prefix, recovery") == (
        "length",
        "prefix",
        "recovery",
    )
    with pytest.raises(ValueError, match="Unknown suite"):
        suite_mod.parse_suites("length,unknown_suite")

    out_dir = tmp_path / "dry"
    rc = suite_mod.main(
        [
            "--dry-run",
            "--fast",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["max_test_context"] == 65536
    assert 1279 in plan["length_boundaries"]
    assert 1280 in plan["length_boundaries"]
    assert 2048 in plan["length_boundaries"]
    assert 4096 in plan["length_boundaries"]
    assert 480000 not in plan["length_boundaries"]
    assert plan["niah_lengths"] == [8192, 32768]


def test_niah_prompt_and_parsers() -> None:
    prompt = suite_mod.build_niah_prompt(4096, 0.5, "74928153")
    assert "74928153" in prompt
    idx = prompt.index("74928153")
    assert 0.35 < idx / len(prompt) < 0.65

    prom = (
        "# HELP vllm:kv_cache_usage_perc KV cache\n"
        'vllm:kv_cache_usage_perc{engine="0"} 0.002\n'
        'vllm:num_requests_running{engine="0"} 0.0\n'
    )
    assert suite_mod.parse_prometheus_gauge(
        prom, "vllm:kv_cache_usage_perc"
    ) == pytest.approx(0.002)
    assert suite_mod.parse_prometheus_gauge(prom, "missing_metric") is None

    mx = (
        "| 0 MetaX C550 | 0 Off | 0000:03:00.0 | 0% Disabled |\n"
        "| 92W / 450W | 35C P0 | 858/65536 MiB | Available |\n"
        "| 1 MetaX C550 | 1 Off | 0000:24:00.0 | 0% Disabled |\n"
        "| 94W / 450W | 37C P0 | 900/65536 MiB | Not Available |\n"
    )
    h = suite_mod.parse_mx_smi_health(mx)
    assert h["gpu_count"] == 2
    assert h["max_gpu_mem_mib"] == 900
    assert h["max_gpu_temp_c"] == 37
    assert h["any_gpu_unavailable"] is True

    mem = "MemTotal:       524288000 kB\nMemAvailable:   419430400 kB\n"
    assert suite_mod.parse_host_ram_gb(mem) == pytest.approx(100.0)


def test_end_to_end_mock_server_pass_and_leak_fail(tmp_path: Path) -> None:
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web

    state: dict[str, Any] = {"kv_usage": 0.0}

    async def _run_case(kv_usage_post: float) -> tuple[int, dict[str, Any]]:
        state["kv_usage"] = 0.0

        async def handle_models(_request: web.Request) -> web.Response:
            return web.json_response(
                {"data": [{"id": "mock-sage21", "max_model_len": 10000}]}
            )

        async def handle_tokenize(request: web.Request) -> web.Response:
            body = await request.json()
            prompt = str(body.get("prompt", ""))
            toks = [1000 + (ord(ch) % 200) for ch in prompt[:512]]
            return web.json_response({"tokens": toks})

        async def handle_metrics(_request: web.Request) -> web.Response:
            txt = (
                f'vllm:kv_cache_usage_perc{{engine="0"}} {state["kv_usage"]}\n'
                'vllm:num_requests_running{engine="0"} 0.0\n'
                'vllm:num_requests_waiting{engine="0"} 0.0\n'
                'vllm:num_preemptions_total{engine="0"} 0.0\n'
            )
            return web.Response(text=txt)

        async def handle_completions(request: web.Request) -> web.StreamResponse:
            try:
                body = await request.json()
            except Exception:
                return web.Response(status=400, text="invalid json")

            max_tokens = body.get("max_tokens", 16)
            temperature = body.get("temperature", 0.0)
            top_p = body.get("top_p", 1.0)
            if (
                not isinstance(max_tokens, int)
                or max_tokens <= 0
                or temperature < 0
                or top_p > 1.0
            ):
                return web.Response(status=400, text="invalid params")

            prompt = body.get("prompt")
            if isinstance(prompt, list) and len(prompt) + max_tokens > 10000:
                return web.Response(status=400, text="prompt too long")

            # After any abort/malformed test completes, switch kv_usage to simulate leak test
            if isinstance(prompt, str) and "19 * 23" in prompt:
                state["kv_usage"] = kv_usage_post
                return web.json_response(
                    {
                        "choices": [{"text": " 437", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                    }
                )

            if isinstance(prompt, str) and "[ARCHIVE RECORD]" in prompt:
                marker = "passkey number is "
                idx = prompt.index(marker) + len(marker)
                key = prompt[idx : idx + 8]
                return web.json_response(
                    {
                        "choices": [{"text": key, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 500, "completion_tokens": 4},
                    }
                )

            if isinstance(prompt, str) and "Count from 1 to 10" in prompt:
                return web.json_response(
                    {
                        "choices": [{"text": " 4, 5, ", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                    }
                )

            if isinstance(prompt, list):
                tag = f"{len(prompt)}:{prompt[:3]}:{prompt[-3:]}"
            else:
                tag = str(prompt)[:32]
            text = f"tok_{tag}_"[:16]
            n_out = min(max_tokens, 32)
            if not body.get("stream", False):
                return web.json_response(
                    {
                        "choices": [
                            {
                                "text": (text * max(1, n_out))[: max(1, n_out * 2)],
                                "finish_reason": "length",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(prompt)
                            if isinstance(prompt, list)
                            else 16,
                            "completion_tokens": n_out,
                        },
                    }
                )

            resp = web.StreamResponse(
                status=200, headers={"Content-Type": "text/event-stream"}
            )
            await resp.prepare(request)
            try:
                await asyncio.sleep(0.01)
                for _ in range(n_out):
                    chunk = {"choices": [{"text": " x", "finish_reason": None}]}
                    await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    await asyncio.sleep(0.002)
                usage_chunk = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": (
                            len(prompt) if isinstance(prompt, list) else 16
                        ),
                        "completion_tokens": n_out,
                    },
                }
                await resp.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
            except (ConnectionResetError, aiohttp.ClientConnectionResetError):
                pass
            return resp

        app = web.Application()
        app.router.add_get("/v1/models", handle_models)
        app.router.add_post("/tokenize", handle_tokenize)
        app.router.add_get("/metrics", handle_metrics)
        app.router.add_post("/v1/completions", handle_completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            out_dir = tmp_path / f"run_{int(kv_usage_post * 1000)}"
            cfg = suite_mod.CornerSuiteConfig(
                base_url=f"http://127.0.0.1:{port}",
                max_test_context=8192,
                settle_sec=0.0,
                recovery_prefill_tokens=512,
                recovery_decode_tokens=8,
                recovery_max_drift_pct=40.0,
                thundering_herd_concurrency=3,
                thundering_herd_tokens=1024,
                output_dir=str(out_dir),
            )
            corner_runner = suite_mod.ReleaseCornerRunner(cfg)
            report = await corner_runner.run()
            rc = 0 if report["status"] == "PASS" else 2
            return rc, report
        finally:
            await runner.cleanup()

    # Clean run -> ALL 6 suites PASS
    rc_ok, rep_ok = asyncio.run(_run_case(kv_usage_post=0.0))
    assert rc_ok == 0, f"Unexpected failures: {rep_ok['gate_failures']}"
    assert rep_ok["status"] == "PASS"
    assert set(rep_ok["by_suite"]) == set(suite_mod.ALL_SUITES)

    # Leaked KV cache post-suite (5.0% > 0.5%) -> strict gate FAILS with exit code 2
    rc_leak, rep_leak = asyncio.run(_run_case(kv_usage_post=0.05))
    assert rc_leak == 2
    assert rep_leak["status"] == "FAIL"
    assert any("post_drain_kv_cache_zero_leak" in f for f in rep_leak["gate_failures"])
