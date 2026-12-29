# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import argparse
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent.parent / "kernvane.py"
spec = importlib.util.spec_from_file_location("kernvane_cli", SCRIPT)
kernvane = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernvane)


class Dist:
    """Stand-in for an installed distribution."""

    def __init__(self, name, version):
        self.metadata = {"Name": name}
        self.version = version


# A MetaX Torch build that kernvane.lock.json does not list.
DEV_TORCH = "2.0.0+metax0.0.0.0"
IMAGE_DISTS = [Dist("torch", DEV_TORCH), Dist("mcoplib", "0.4.16")]


class KernvaneTest(unittest.TestCase):
    def test_plan_has_both_sources(self):
        info = json.loads(
            subprocess.check_output((sys.executable, str(SCRIPT), "plan"), text=True)
        )
        marker = f"kernvane.g{info['checkout'][:12]}"
        self.assertTrue(info["engine_version"].endswith(marker))
        self.assertTrue(info["backend_version_base"].endswith(f"{marker}.precompiled"))
        self.assertTrue(info["kernels_version"].endswith(f"+{marker}"))
        self.assertEqual(info["lock"]["engine"]["ref"], "v0.33.0")

    def test_build_rejects_non_linux(self):
        with patch.object(kernvane.sys, "platform", "darwin"):
            with self.assertRaisesRegex(ValueError, "Linux build host"):
                kernvane.require_build_environment(kernvane.plan())

    def test_build_does_not_resolve_wheels(self):
        cmd = kernvane.wheel_command(Path("/src/engine"), Path("/tmp/wheels"))
        for arg in ("--no-index", "--no-deps", "--no-build-isolation"):
            self.assertIn(arg, cmd)
        self.assertEqual(cmd[-1], "/src/engine")

    def test_build_ignores_inherited_upstream_wheel_override(self):
        with patch.dict(
            os.environ,
            {
                "VLLM_PRECOMPILED_WHEEL_LOCATION": "/foreign.whl",
                "VLLM_USE_PRECOMPILED": "1",
                "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM": "9.9.9",
            },
        ):
            env = kernvane.build_environment(2, "source")
        self.assertNotIn("VLLM_PRECOMPILED_WHEEL_LOCATION", env)
        self.assertNotIn("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM", env)
        self.assertEqual(env["VLLM_USE_PRECOMPILED"], "0")
        self.assertEqual(env["USE_PRECOMPILED_KERNEL"], "0")

    def test_serve_uses_local_wheel_versions(self):
        args = argparse.Namespace(
            model="local-model",
            host="127.0.0.1",
            port=8000,
            provider=None,
            extra=["--", "--max-num-seqs", "1"],
        )
        info = kernvane.plan()
        with (
            patch.object(kernvane, "plan", return_value=info),
            patch.object(
                kernvane,
                "version",
                side_effect=[
                    info["engine_version"],
                    info["backend_version_base"] + ".maca3.10.1.3.torch2.13.0",
                    info["kernels_version"],
                ],
            ),
            patch.object(kernvane.os, "execve") as execve,
        ):
            kernvane.serve(args)
        _, cmd, env = execve.call_args.args
        self.assertIn("vllm.entrypoints.openai.api_server", cmd)
        self.assertIn("-I", cmd)
        self.assertEqual(cmd[-2:], ["--max-num-seqs", "1"])
        self.assertEqual(env["USE_PRECOMPILED_KERNEL"], "1")

    def test_serve_defaults_maca_clang_path(self):
        args = argparse.Namespace(
            model="local-model",
            host="127.0.0.1",
            port=8000,
            provider=None,
            extra=[],
        )
        info = kernvane.plan()
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "mxgpu_llvm", "bin").mkdir(parents=True)
            with (
                patch.object(kernvane, "plan", return_value=info),
                patch.object(
                    kernvane,
                    "version",
                    side_effect=[
                        info["engine_version"],
                        info["backend_version_base"] + ".maca3.10.1.3.torch2.13.0",
                        info["kernels_version"],
                    ],
                ),
                patch.object(kernvane.os, "execve") as execve,
                patch.dict(
                    os.environ,
                    {"MACA_PATH": tmp, "MACA_CLANG_PATH": ""},
                    clear=False,
                ),
            ):
                kernvane.serve(args)
        _, _, env = execve.call_args.args
        self.assertEqual(env["MACA_CLANG_PATH"], str(Path(tmp) / "mxgpu_llvm" / "bin"))

    def test_source_profile_is_distinct(self):
        precompiled = kernvane.plan("precompiled")
        source = kernvane.plan("source")
        self.assertEqual(precompiled["engine_version"], source["engine_version"])
        self.assertTrue(source["backend_version_base"].endswith(".source"))
        self.assertEqual(kernvane.PROVIDERS[source["provider"]], "0")

    def test_serve_refuses_unbundled_engine(self):
        with patch.object(kernvane, "version", return_value="0.33.0"):
            with self.assertRaisesRegex(ValueError, "all three Kernvane wheels"):
                kernvane.serve(argparse.Namespace(provider=None))

    def plan_with_dev_runtime(self):
        info = kernvane.plan()
        dev = {"id": "dev-image", "status": "dev", "torch": DEV_TORCH}
        info["lock"]["build"]["runtimes"].append(dev)
        info["lock"]["build"]["python"] = [
            f"{sys.version_info.major}.{sys.version_info.minor}"
        ]
        return info, dev

    def test_plan_defaults_to_the_validated_runtime(self):
        info = kernvane.plan()
        self.assertEqual(info["runtime"]["status"], "validated")
        self.assertEqual(info["runtime"]["torch"], "2.13.0+metax3.10.1.3")

    def test_plan_rejects_an_unknown_runtime(self):
        with self.assertRaisesRegex(ValueError, "Unknown runtime"):
            kernvane.plan(runtime_id="no-such-runtime")

    def test_lock_lists_one_validated_runtime(self):
        lock = json.loads(kernvane.LOCK.read_text(encoding="utf-8"))
        lock["build"]["runtimes"].append(
            {"id": "other", "status": "validated", "torch": "0"}
        )
        with self.assertRaisesRegex(ValueError, "exactly one validated"):
            kernvane.select_runtime(lock)

    def test_build_names_the_runtime_of_an_unselected_torch(self):
        info, _ = self.plan_with_dev_runtime()
        with (
            patch.object(kernvane.sys, "platform", "linux"),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
        ):
            with self.assertRaisesRegex(
                ValueError, "select it with --runtime dev-image"
            ):
                kernvane.require_build_environment(info)

    def test_build_accepts_a_selected_dev_runtime(self):
        info, dev = self.plan_with_dev_runtime()
        info["runtime"] = dev
        with (
            patch.object(kernvane.sys, "platform", "linux"),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
            patch.dict(os.environ, {"MACA_PATH": sys.base_prefix}),
            patch.object(kernvane.shutil, "which", return_value="/tools/cmake_maca"),
        ):
            kernvane.require_build_environment(info)

    def test_jobs_are_bounded_by_the_cgroup_quota(self):
        cpus = set(range(160))
        with (
            patch.object(
                kernvane.os, "sched_getaffinity", return_value=cpus, create=True
            ),
            patch.object(kernvane, "cgroup_cpu_quota", return_value=12),
            patch.dict(os.environ, {"MAX_JOBS": ""}),
        ):
            self.assertEqual(kernvane.resolve_jobs(), 12)
            self.assertEqual(kernvane.resolve_jobs(160), 12)
            self.assertEqual(kernvane.resolve_jobs(4), 4)
            with patch.dict(os.environ, {"MAX_JOBS": "6"}):
                self.assertEqual(kernvane.resolve_jobs(), 6)

    def test_jobs_use_the_affinity_without_a_quota(self):
        with (
            patch.object(
                kernvane.os,
                "sched_getaffinity",
                return_value=set(range(8)),
                create=True,
            ),
            patch.object(kernvane, "cgroup_cpu_quota", return_value=None),
            patch.dict(os.environ, {"MAX_JOBS": ""}),
        ):
            self.assertEqual(kernvane.resolve_jobs(), 8)
            self.assertEqual(kernvane.resolve_jobs(160), 8)

    def test_cgroup_quota_is_read_from_v2_or_v1(self):
        v2, quota, period = (
            "/sys/fs/cgroup/cpu.max",
            "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
            "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
        )
        files = {v2: "max 100000\n", quota: "1500000\n", period: "100000\n"}

        def read_text(path, *args, **kwargs):
            if str(path) not in files:
                raise FileNotFoundError(path)
            return files[str(path)]

        with patch.object(kernvane.Path, "read_text", read_text):
            self.assertEqual(kernvane.cgroup_cpu_quota(), 15)
            files[v2] = "1200000 100000\n"
            self.assertEqual(kernvane.cgroup_cpu_quota(), 12)
            del files[v2]
            files[quota] = "-1\n"
            self.assertIsNone(kernvane.cgroup_cpu_quota())

    def test_build_passes_a_detected_offload_arch(self):
        with (
            patch.dict(os.environ, {"CUCC_TARGETS": "", "MACA_PATH": "/opt/maca"}),
            patch.object(
                kernvane.subprocess, "check_output", return_value="xcore1002\n"
            ),
        ):
            env = kernvane.build_environment(2, "source")
        self.assertEqual(env["CUCC_TARGETS"], "xcore1002")

    def test_build_keeps_the_callers_offload_arch(self):
        with patch.dict(os.environ, {"CUCC_TARGETS": "xcore1000"}):
            env = kernvane.build_environment(2, "source")
        self.assertEqual(env["CUCC_TARGETS"], "xcore1000")

    def test_build_leaves_the_arch_to_cu_bridge_without_a_helper(self):
        with (
            patch.dict(os.environ, {"CUCC_TARGETS": "", "MACA_PATH": "/opt/maca"}),
            patch.object(kernvane.subprocess, "check_output", side_effect=OSError),
        ):
            env = kernvane.build_environment(2, "source")
        self.assertFalse(env.get("CUCC_TARGETS"))

    def test_public_requirements_skip_private_wheels(self):
        lines = list(kernvane.public_requirements())
        self.assertIn("numba == 0.65.0", lines)
        self.assertIn("regex", lines)
        self.assertFalse([line for line in lines if kernvane.is_private(line)])

    def test_private_wheels_come_from_the_private_requirements(self):
        names = kernvane.private_wheel_names()
        self.assertIn("torch", names)
        self.assertIn("mcoplib", names)
        self.assertTrue(all(not name.startswith("-") for name in names))

    def test_private_pins_freeze_the_image_wheels(self):
        dists = IMAGE_DISTS + [
            Dist("flash_attn", "2.6.3+metax3.10.2.6torch2.10"),
            Dist("numpy", "1.26.4"),
        ]
        with patch.object(kernvane, "distributions", return_value=dists):
            pins = kernvane.installed_private_wheels()
            gaps = kernvane.missing_private_wheels(pins)
        self.assertEqual(pins["torch"], f"torch=={DEV_TORCH}")
        self.assertEqual(pins["mcoplib"], "mcoplib==0.4.16")
        self.assertNotIn("numpy", pins)
        self.assertIn("deep_gemm", gaps)
        self.assertNotIn("mcoplib", gaps)

    def test_deps_write_filtered_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(kernvane, "distributions", return_value=IMAGE_DISTS),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
            redirect_stderr(io.StringIO()),
        ):
            command = kernvane.deps("source", Path(tmp), dry_run=True)
            constraints = (Path(tmp) / "constraints.txt").read_text()
            runtime = (Path(tmp) / "requirements.txt").read_text()
            build = (Path(tmp) / "build-requirements.txt").read_text()
        self.assertEqual(
            command[command.index("-c") + 1], str(Path(tmp) / "constraints.txt")
        )
        self.assertEqual(
            command[-4:],
            [
                "-r",
                str(Path(tmp) / "requirements.txt"),
                "-r",
                str(Path(tmp) / "build-requirements.txt"),
            ],
        )
        self.assertIn(f"torch=={DEV_TORCH}", constraints)
        self.assertIn("mcoplib==0.4.16", constraints)
        self.assertIn("numba == 0.65.0", runtime)
        self.assertIn("setuptools-rust>=1.9.0", build)
        self.assertNotIn("metax", runtime + build)

    def test_deps_refuse_the_precompiled_provider_without_mcoplib(self):
        with (
            patch.object(kernvane, "distributions", return_value=IMAGE_DISTS[:1]),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
        ):
            with self.assertRaisesRegex(ValueError, "mcoplib"):
                kernvane.deps("precompiled", dry_run=True)

    def test_dev_build_strips_private_pins_from_the_exported_copy(self):
        files = {
            "requirements/maca.txt": "-r maca_private.txt\n-r common.txt\nnumba == 0.65.0\n",
            "requirements/maca_private.txt": (
                "--extra-index-url https://example.invalid/simple\n"
                "mcoplib==0.4.16\ntorch==2.13.0+metax3.10.1.3\n"
            ),
            "requirements/common.txt": "regex\n",
            "pyproject.toml": (
                "[build-system]\nrequires = [\n"
                '    "torch==2.13.0+metax3.10.1.3",\n'
                '    "wheel",\n'
                "]\n"
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text, encoding="utf-8")
            kernvane.strip_private_requirements(root)
            kept = {name: (root / name).read_text(encoding="utf-8") for name in files}
        self.assertEqual(
            kept["requirements/maca.txt"], "-r common.txt\nnumba == 0.65.0\n"
        )
        self.assertEqual(kept["requirements/common.txt"], "regex\n")
        self.assertEqual(
            kept["requirements/maca_private.txt"],
            "--extra-index-url https://example.invalid/simple\nmcoplib==0.4.16\n",
        )
        self.assertEqual(
            kept["pyproject.toml"], '[build-system]\nrequires = [\n    "wheel",\n]\n'
        )

    def test_env_reuses_and_freezes_the_image_wheels(self):
        commands = []

        def create_venv(command):
            commands.append(command)
            Path(command[-1]).mkdir(parents=True)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(kernvane, "distributions", return_value=IMAGE_DISTS),
            patch.object(kernvane, "version", return_value=DEV_TORCH),
            patch.object(kernvane.subprocess, "check_call", side_effect=create_venv),
        ):
            target = Path(tmp) / "env"
            kernvane.create_env(target)
            constraints = (target / kernvane.CONSTRAINTS).read_text()
            resolved = target.resolve()
        self.assertEqual(
            commands,
            [[sys.executable, "-m", "venv", "--system-site-packages", str(resolved)]],
        )
        self.assertEqual(constraints, f"mcoplib==0.4.16\ntorch=={DEV_TORCH}\n")

    def test_env_refuses_a_python_without_the_image_runtime(self):
        with patch.object(kernvane, "version", return_value="2.10.0"):
            with self.assertRaisesRegex(ValueError, "image Python"):
                kernvane.create_env(Path("unused-env"))

    def test_infer_tp_size(self):
        self.assertEqual(kernvane._infer_tp_size(["-tp", "8"]), 8)
        self.assertEqual(kernvane._infer_tp_size(["--tensor-parallel-size", "4"]), 4)
        self.assertEqual(kernvane._infer_tp_size(["--tensor-parallel-size=8"]), 8)
        self.assertEqual(kernvane._infer_tp_size(["--max-num-seqs", "8"]), 1)

    def test_serve_with_mooncake_dram_manages_master_and_config(self):
        args = argparse.Namespace(
            model="local-model",
            host="127.0.0.1",
            port=8100,
            provider=None,
            mooncake_dram_gb=32,
            mooncake_master_port=50151,
            mooncake_metrics_port=19003,
            mooncake_buffer_size="8GB",
            mooncake_protocol="tcp",
            extra=["--", "-tp", "8", "--max-model-len", "524288"],
        )
        info = kernvane.plan()
        spawned: list[tuple[list[str], dict[str, str]]] = []
        captured_cfg: dict[str, object] = {}

        class _FakeProc:
            def __init__(self, cmd, env):
                self.cmd = cmd
                self.env = env
                self.returncode = None
                self.terminated = False

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.returncode = 0
                return 0

            def terminate(self):
                self.terminated = True
                self.returncode = 0

            def kill(self):
                self.returncode = -9

        def fake_popen(cmd, env=None, **_kwargs):
            spawned.append((list(cmd), dict(env or {})))
            if "api_server" in " ".join(cmd):
                cfg_path = Path(env["MOONCAKE_CONFIG_PATH"])
                captured_cfg.update(json.loads(cfg_path.read_text(encoding="utf-8")))
            return _FakeProc(cmd, env)

        fake_mc = kernvane._load_mooncake_helper()
        with (
            patch.object(kernvane, "plan", return_value=info),
            patch.object(
                kernvane,
                "version",
                side_effect=[
                    info["engine_version"],
                    info["backend_version_base"] + ".maca3.10.1.3.torch2.13.0",
                    info["kernels_version"],
                ],
            ),
            patch.object(kernvane, "_load_mooncake_helper", return_value=fake_mc),
            patch.object(
                fake_mc,
                "check_mooncake_runtime",
                return_value={
                    "master_bin": "/opt/conda/bin/mooncake_master",
                    "needed_gb": 320.0,
                    "available_gb": 800.0,
                },
            ),
            patch.object(kernvane, "_wait_tcp_port"),
            patch.object(kernvane.subprocess, "Popen", side_effect=fake_popen),
        ):
            kernvane.serve(args)

        self.assertEqual(len(spawned), 2)
        master_cmd, _ = spawned[0]
        vllm_cmd, vllm_env = spawned[1]
        self.assertEqual(master_cmd[0], "/opt/conda/bin/mooncake_master")
        self.assertIn("-rpc_port=50151", master_cmd)
        self.assertIn("-default_kv_lease_ttl=60000", master_cmd)
        self.assertIn("--enable-prefix-caching", vllm_cmd)
        kv_idx = vllm_cmd.index("--kv-transfer-config")
        self.assertEqual(
            json.loads(vllm_cmd[kv_idx + 1]),
            {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
        )
        self.assertIn("MOONCAKE_CONFIG_PATH", vllm_env)
        self.assertEqual(captured_cfg["global_segment_size"], "32GB")
        self.assertEqual(captured_cfg["master_server_address"], "127.0.0.1:50151")

    def test_serve_rejects_conflicting_mooncake_flags(self):
        info = kernvane.plan()
        base_args = dict(
            model="local-model",
            host="127.0.0.1",
            port=8100,
            provider=None,
            mooncake_dram_gb=32,
            mooncake_master_port=50151,
            mooncake_metrics_port=19003,
            mooncake_buffer_size="8GB",
            mooncake_protocol="tcp",
        )
        for bad_extra, msg in (
            (["--kv-transfer-config", "{}"], "Do not pass --kv-transfer-config"),
            (["--no-enable-prefix-caching"], "requires prefix caching"),
        ):
            args = argparse.Namespace(**base_args, extra=bad_extra)
            with patch.object(
                kernvane,
                "version",
                side_effect=[
                    info["engine_version"],
                    info["backend_version_base"] + ".maca3.10.1.3.torch2.13.0",
                    info["kernels_version"],
                ],
            ):
                with self.assertRaisesRegex(ValueError, msg):
                    kernvane.serve(args)

    def test_serve_profile_sage21_agent_fast_adaptive_k(self):
        flags, env, added = kernvane.apply_serve_profile(
            "sage21-agent-tp8-fast",
            [],
            {"VLLM_METAX_ADAPTIVE_K_PRIOR_P": "0.55"},
        )
        spec_idx = flags.index("--speculative-config")
        spec_cfg = json.loads(flags[spec_idx + 1])
        self.assertEqual(spec_cfg["method"], "mtp")
        self.assertEqual(spec_cfg["num_speculative_tokens"], 7)
        self.assertEqual(
            spec_cfg["num_speculative_tokens_per_batch_size"],
            [[1, 4, 4], [5, 16, 3]],
        )
        self.assertEqual(env["KERNVANE_SAGE21_INT8_KV_656"], "1")
        self.assertEqual(env["VLLM_METAX_ADAPTIVE_K"], "1")
        self.assertEqual(env["VLLM_METAX_ADAPTIVE_K_TIERS"], "3,4,7")
        self.assertEqual(env["VLLM_METAX_ADAPTIVE_K_MAX_BS"], "8")
        self.assertEqual(env["VLLM_METAX_ADAPTIVE_K_GAMMA"], "0.13")
        # Explicit user env override must win over profile default (0.60).
        self.assertEqual(env["VLLM_METAX_ADAPTIVE_K_PRIOR_P"], "0.55")
        self.assertNotIn("VLLM_METAX_ADAPTIVE_K_PRIOR_P", added)

        # Mooncake lowers gpu-memory-utilization from 0.90 to 0.88.
        mc_flags, _, _ = kernvane.apply_serve_profile(
            "sage21-agent-tp8-fast", [], {}, mooncake_dram_gb=32
        )
        util_idx = mc_flags.index("--gpu-memory-utilization")
        self.assertEqual(mc_flags[util_idx + 1], "0.88")

        # Enforces the Sage21 block-size=256 guardrail.
        with self.assertRaisesRegex(ValueError, "--block-size 256"):
            kernvane.apply_serve_profile(
                "sage21-agent-tp8-fast", ["--block-size", "64"], {}
            )

    def test_build_produces_three_wheels_including_kernvane_kernels(self):
        info = kernvane.plan()
        commands: list[list[str]] = []

        def fake_export(destination, _archive):
            pkg = destination / "packages" / "kernvane-kernels"
            pkg.mkdir(parents=True)
            (destination / "engine").mkdir(parents=True)
            (pkg / "pyproject.toml").write_text(
                '[project]\nname = "kernvane-kernels"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )

        def fake_run(cmd, env=None, check=False):
            commands.append(list(cmd))
            staged = Path(cmd[cmd.index("--wheel-dir") + 1])
            target = Path(cmd[-1])
            if target.name == "engine":
                (staged / "vllm-0.33.0+empty.whl").write_bytes(b"vllm-wheel")
            elif target.name == "kernvane-kernels":
                toml_text = (target / "pyproject.toml").read_text(encoding="utf-8")
                self.assertIn(f'version = "{info["kernels_version"]}"', toml_text)
                (staged / "kernvane_kernels-0.1.0+test-py3-none-any.whl").write_bytes(
                    b"kernels-wheel"
                )
            else:
                self.assertEqual(
                    env["KERNVANE_KERNELS_VERSION"], info["kernels_version"]
                )
                (staged / "vllm_metax-0.33.0+test.whl").write_bytes(b"metax-wheel")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(kernvane, "plan", return_value=info),
            patch.object(kernvane, "require_build_environment"),
            patch.object(kernvane, "git", return_value=""),
            patch.object(kernvane, "resolve_jobs", return_value=4),
            patch.object(kernvane, "build_environment", return_value={}),
            patch.object(kernvane, "build_host", return_value={"jobs": 4}),
            patch.object(kernvane, "export_source", side_effect=fake_export),
            patch.object(kernvane.subprocess, "run", side_effect=fake_run),
        ):
            out = Path(tmp) / "wheels"
            kernvane.build(out)
            manifest = json.loads((out / "build.json").read_text(encoding="utf-8"))
            built = sorted(p.name for p in out.glob("*.whl"))

        self.assertEqual(len(commands), 3)
        self.assertEqual(
            built,
            [
                "kernvane_kernels-0.1.0+test-py3-none-any.whl",
                "vllm-0.33.0+empty.whl",
                "vllm_metax-0.33.0+test.whl",
            ],
        )
        self.assertEqual(sorted(manifest["wheels"].keys()), built)

    def test_kernvane_kernels_wheel_bundles_csrc_sources(self):
        info = kernvane.plan()
        with tempfile.TemporaryDirectory() as tmp:
            pkg_copy = Path(tmp) / "kernvane-kernels"
            wheel_dir = Path(tmp) / "wheels"
            wheel_dir.mkdir()
            shutil.copytree(
                kernvane.KERNELS_PACKAGE,
                pkg_copy,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            kernvane.stamp_kernels_version(pkg_copy, info["kernels_version"])
            subprocess.run(
                kernvane.wheel_command(pkg_copy, wheel_dir),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wheels = list(wheel_dir.glob("kernvane_kernels-*.whl"))
            self.assertEqual(len(wheels), 1)
            with zipfile.ZipFile(wheels[0]) as zf:
                names = set(zf.namelist())
            for expected in (
                "kernvane_kernels/runtime/c550_build.py",
                "kernvane_kernels/csrc/c550/c550_decode_ops.cu",
                "kernvane_kernels/csrc/c550/c550_qwen4_ops.cu",
                "kernvane_kernels/csrc/attention/masked_mha_ctk64.cu",
                "kernvane_kernels/csrc/common/c550_primitives.cuh",
                "kernvane_kernels/csrc/attention/int8_paged_mqa.cu",
                "kernvane_kernels/csrc/attention/wave64_radix_topk.cu",
                "kernvane_kernels/csrc/common/arch.cuh",
                "kernvane_kernels/csrc/common/lds_swizzle.cuh",
                "kernvane_kernels/csrc/common/mma_atom.cuh",
                "kernvane_kernels/csrc/common/watchdog.cuh",
                "kernvane_kernels/csrc/common/wave64_reduce.cuh",
                "kernvane_kernels/csrc/linear_attn/kda_decode.cu",
            ):
                self.assertIn(expected, names)

    def test_serve_requires_matching_kernel_wheel_even_with_fast_paths_off(self):
        info = kernvane.plan()
        for installed, message in (
            (kernvane.PackageNotFoundError("kernvane-kernels"), "is not installed"),
            ("0.1.0+stale", "does not match checkout version"),
        ):
            with (
                self.subTest(message=message),
                patch.dict(os.environ, {"KERNVANE_KERNELS_ENABLE": "0"}),
                patch.object(
                    kernvane,
                    "version",
                    side_effect=[
                        info["engine_version"],
                        info["backend_version_base"] + ".maca3.10.1.3.torch2.13.0",
                        installed,
                    ],
                ),
                self.assertRaisesRegex(ValueError, message),
            ):
                kernvane.serve(argparse.Namespace(provider=None))

    def test_build_native_offload_transfer_config_cpu_and_tiering(self):
        cpu_cfg = kernvane.build_native_offload_transfer_config(
            64,
            eviction_policy="arc",
            store_threshold=2,
            engine_id="eng-cpu-1",
        )
        self.assertEqual(cpu_cfg["kv_connector"], "OffloadingConnector")
        self.assertEqual(cpu_cfg["kv_role"], "kv_both")
        self.assertEqual(cpu_cfg["engine_id"], "eng-cpu-1")
        extra = cpu_cfg["kv_connector_extra_config"]
        self.assertEqual(extra["spec_name"], "CPUOffloadingSpec")
        self.assertEqual(extra["cpu_bytes_to_use"], 64 * (1024**3))
        self.assertEqual(extra["eviction_policy"], "arc")
        self.assertEqual(extra["store_threshold"], 2)

        tier_cfg = kernvane.build_native_offload_transfer_config(
            48,
            tiering_fs_dir=Path("/tmp/kv_l3"),
            eviction_policy="lru",
            engine_id="eng-tier-1",
        )
        t_extra = tier_cfg["kv_connector_extra_config"]
        self.assertEqual(t_extra["spec_name"], "TieringOffloadingSpec")
        self.assertEqual(t_extra["cpu_bytes_to_use"], 48 * (1024**3))
        self.assertEqual(len(t_extra["secondary_tiers"]), 1)
        self.assertEqual(t_extra["secondary_tiers"][0]["type"], "fs")
        self.assertEqual(t_extra["secondary_tiers"][0]["root_dir"], "/tmp/kv_l3")

        with self.assertRaises(ValueError):
            kernvane.build_native_offload_transfer_config(0)
        with self.assertRaises(ValueError):
            kernvane.build_native_offload_transfer_config(
                32, tiering_fs_dir="/tmp/kv_l3", store_threshold=2
            )

    def test_serve_cpu_offload_dry_run_and_mutual_exclusion(self):
        base_ns = dict(
            model="/models/sage21",
            host="127.0.0.1",
            port=8100,
            profile="sage21-agent-tp8-fast",
            dry_run=True,
            provider=None,
            mooncake_dram_gb=None,
            cpu_offload_gb=64,
            tiering_fs_dir=Path("/tmp/kv_tier"),
            offload_eviction_policy="lru",
            offload_store_threshold=0,
            extra=[],
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            kernvane.serve(argparse.Namespace(**base_ns))
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["profile"], "sage21-agent-tp8-fast")
        self.assertEqual(
            payload["kv_transfer_config"]["kv_connector"], "OffloadingConnector"
        )
        self.assertEqual(
            payload["kv_transfer_config"]["kv_connector_extra_config"]["spec_name"],
            "TieringOffloadingSpec",
        )
        cmd = payload["vllm_cmd"]
        util_idx = cmd.index("--gpu-memory-utilization")
        self.assertEqual(cmd[util_idx + 1], "0.88")
        self.assertIn("--kv-transfer-config", cmd)

        # Mutually exclusive with --mooncake-dram-gb
        conflict = dict(base_ns, mooncake_dram_gb=32)
        with self.assertRaisesRegex(ValueError, "Do not combine --mooncake-dram-gb"):
            kernvane.serve(argparse.Namespace(**conflict))

        # --tiering-fs-dir requires --cpu-offload-gb
        missing_cpu = dict(base_ns, cpu_offload_gb=None)
        with self.assertRaisesRegex(ValueError, "requires --cpu-offload-gb"):
            kernvane.serve(argparse.Namespace(**missing_cpu))

        # Cannot combine with explicit --kv-transfer-config
        explicit_kv = dict(base_ns, extra=["--kv-transfer-config", "{}"])
        with self.assertRaisesRegex(ValueError, "Do not pass --kv-transfer-config"):
            kernvane.serve(argparse.Namespace(**explicit_kv))

        # Cannot disable prefix caching
        no_apc = dict(base_ns, extra=["--no-enable-prefix-caching"])
        with self.assertRaisesRegex(ValueError, "requires prefix caching"):
            kernvane.serve(argparse.Namespace(**no_apc))

    def test_offload_shm_cleanup_and_capacity_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            shm = Path(tmp)
            target_a = shm / "vllm_offload_eng123.mmap"
            target_b = shm / "vllm_offload_eng123.mmap.1"
            unrelated = shm / "vllm_offload_other.mmap"
            for p in (target_a, target_b, unrelated):
                p.write_bytes(b"x")

            removed = kernvane._cleanup_offload_shm("eng123", shm_dir=shm)
            self.assertEqual(removed, 2)
            self.assertFalse(target_a.exists())
            self.assertFalse(target_b.exists())
            self.assertTrue(unrelated.exists())

            fake_usage = shutil._ntuple_diskusage(
                total=128 * (1024**3),
                used=100 * (1024**3),
                free=28 * (1024**3),
            )
            with patch.object(kernvane.shutil, "disk_usage", return_value=fake_usage):
                kernvane._check_offload_shm_capacity(16, shm_dir=shm)
                with self.assertRaisesRegex(ValueError, "available"):
                    kernvane._check_offload_shm_capacity(64, shm_dir=shm)

    def test_env_check_and_nic_classification(self):
        fake_smi = (
            "Driver Version: 3.100.1\n"
            "| 0     MetaX C550 | 0 Off | 0000:03:00.0 | 0% Disabled |\n"
            "| 92W / 450W | 32C P0 | 858/65536 MiB | Available |\n"
            "| 1     MetaX C550 | 1 Off | 0000:24:00.0 | 0% Disabled |\n"
            "| 91W / 450W | 33C P0 | 858/65536 MiB | Available |\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            ib_dir = Path(tmp, "infiniband")
            (ib_dir / "mlx5_0" / "ports" / "1").mkdir(parents=True)
            (ib_dir / "mlx5_0" / "ports" / "1" / "link_layer").write_text(
                "InfiniBand\n", encoding="utf-8"
            )
            self.assertEqual(kernvane._probe_nic_class(ib_dir), "ib_mlx5")

            roce_dir = Path(tmp, "roce")
            (roce_dir / "bnxt_re0" / "ports" / "1").mkdir(parents=True)
            (roce_dir / "bnxt_re0" / "ports" / "1" / "link_layer").write_text(
                "Ethernet\n", encoding="utf-8"
            )
            self.assertEqual(kernvane._probe_nic_class(roce_dir), "roce")

            empty_dir = Path(tmp, "empty")
            empty_dir.mkdir()
            self.assertEqual(kernvane._probe_nic_class(empty_dir), "none")

        with (
            patch.object(kernvane.shutil, "which", return_value="/usr/bin/mx-smi"),
            patch.object(kernvane.subprocess, "check_output", return_value=fake_smi),
        ):
            gpu = kernvane._probe_mx_smi()
        self.assertEqual(gpu["model"], "MetaX C550")
        self.assertEqual(gpu["count"], 2)
        self.assertEqual(gpu["available"], 2)
        self.assertEqual(gpu["driver"], "3.100.1")

        fp = kernvane.env_check()
        self.assertIn("git_sha", fp)
        self.assertIn("gpu", fp)
        self.assertIn("packages", fp)

    def test_record_experiment_appends_jsonl_and_blocks_private_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "experiments.jsonl")
            entry = kernvane.record_experiment(
                model="Sage-S2.1-Flash-W8A8",
                profile="sage21-agent-tp8",
                topic="eplb",
                change="Skip dummy device all-gather for CPU-staged Gloo EPLB",
                baseline="3.62 GiB KV, 13.84s profile",
                result="9.91 GiB KV (+6.29 GiB/rank), 6.79s profile",
                accuracy="pass (Math + 16K NIAH)",
                mxkw_errors=0,
                verdict="keep",
                reason="Gloo transfers stay on CPU; skipping dummy device collective frees 6.29 GiB/rank.",
                ref="PR #70",
                date="2026-12-21",
                git_sha="cc5370401234",
                probe_env=False,
                output_path=out,
            )
            lines = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0]), entry)

            with self.assertRaisesRegex(ValueError, "private IPv4"):
                kernvane.record_experiment(
                    model="Sage-S2.1-Flash-W8A8",
                    profile="custom",
                    topic="comm",
                    change="Ran on 10.140.158.130",
                    baseline="100 ms",
                    result="90 ms",
                    verdict="wip",
                    reason="test",
                    probe_env=False,
                    output_path=out,
                )

            with self.assertRaisesRegex(ValueError, "local filesystem path"):
                kernvane.record_experiment(
                    model="/data/Sage-S2.1-Flash-W8A8",
                    profile="custom",
                    topic="comm",
                    change="Test",
                    baseline="100 ms",
                    result="90 ms",
                    verdict="wip",
                    reason="test",
                    probe_env=False,
                    output_path=out,
                )


if __name__ == "__main__":
    unittest.main()
