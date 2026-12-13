# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""Plan, build, or start the bundled Kernvane serving stack."""

import argparse
import hashlib
import json
import math
import os
import regex as re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "kernvane.lock.json"
REQUIREMENTS = ROOT / "requirements"
PRIVATE_REQUIREMENTS = "maca_private.txt"
CONSTRAINTS = "kernvane-constraints.txt"
PROVIDERS = {"precompiled": "1", "source": "0"}
PRIVATE_MARKERS = ("+metax", "+maca")


def git(*args):
    return subprocess.check_output(("git", "-C", str(ROOT), *args), text=True).strip()


def select_runtime(lock, runtime_id=None):
    """Return the named runtime, or the single validated one by default."""
    runtimes = lock["build"]["runtimes"]
    if runtime_id is None:
        default = [entry for entry in runtimes if entry["status"] == "validated"]
        if len(default) != 1:
            raise ValueError("The lock must list exactly one validated runtime.")
        return default[0]
    for entry in runtimes:
        if entry["id"] == runtime_id:
            return entry
    known = ", ".join(entry["id"] for entry in runtimes)
    raise ValueError(f"Unknown runtime {runtime_id!r}. Known runtimes: {known}")


def plan(provider=None, runtime_id=None):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    provider = provider or lock["build"]["default_provider"]
    commit = git("rev-parse", "HEAD")
    suffix = f"kernvane.g{commit[:12]}"
    release = lock["build"]["version"]
    engine_tree = git("rev-parse", "HEAD:engine")
    return {
        "checkout": commit,
        "engine_tree": engine_tree,
        "engine_pristine": engine_tree == lock["engine"]["tree"],
        "engine_version": f"{release}+empty.{suffix}",
        "backend_version_base": f"{release}+{suffix}.{provider}",
        "provider": provider,
        "runtime": select_runtime(lock, runtime_id),
        "lock": lock,
    }


def require_build_environment(info):
    config = info["lock"]["build"]
    runtime = info["runtime"]
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if sys.platform != "linux" or python_version not in config["python"]:
        raise ValueError("Build on a Linux build host using Python 3.11 or 3.12.")
    expected_torch = runtime["torch"]
    installed_torch = version("torch")
    if installed_torch != expected_torch:
        listed = [
            entry["id"]
            for entry in config["runtimes"]
            if entry["torch"] == installed_torch
        ]
        if listed:
            raise ValueError(
                f"The installed torch=={installed_torch} is runtime "
                f"{listed[0]!r}; select it with --runtime {listed[0]}."
            )
        raise ValueError(f"Prepare the pinned MetaX runtime: torch=={expected_torch}.")
    if not os.environ.get("MACA_PATH") or not Path(os.environ["MACA_PATH"]).is_dir():
        raise ValueError("Set MACA_PATH to the SDK installed on the build host.")
    if not shutil.which("cmake_maca"):
        raise ValueError("Add the SDK's cmake_maca to PATH.")


def wheel_command(source, output):
    return [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--no-build-isolation",
        "--no-deps",
        "--no-index",
        "--wheel-dir",
        str(output),
        str(source),
    ]


def export_source(destination, archive):
    with archive.open("wb") as stream:
        subprocess.run(
            ("git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"),
            stdout=stream,
            check=True,
        )
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")


def target_arch():
    """Return the offload arch for cu-bridge, or None to let cu-bridge detect it."""
    explicit = os.environ.get("CUCC_TARGETS", "").strip()
    if explicit:
        return explicit
    helper = (
        Path(os.environ.get("MACA_PATH") or "/opt/maca") / "bin" / "__metaxgpu_arch"
    )
    try:
        report = subprocess.check_output((str(helper),), text=True, timeout=30).split()
    except (OSError, subprocess.SubprocessError):
        return None
    return ",".join(dict.fromkeys(report)) or None


def cgroup_cpu_quota():
    """Return the CPU quota of the current cgroup in cores, or None if unrestricted."""
    limits: list[float | None] = []
    try:  # cgroup v2
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        limits.append(None if quota == "max" else int(quota) / int(period))
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        cfs_quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        cfs_period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        limits.append(cfs_quota / cfs_period if cfs_quota > 0 else None)
    except (OSError, ValueError):
        pass
    return next((math.ceil(limit) for limit in limits if limit), None)


def resolve_jobs(requested=None):
    """Bound build parallelism by the cgroup CPU quota, not the host core count."""
    affinity = getattr(os, "sched_getaffinity", None)
    usable = len(affinity(0)) if affinity else os.cpu_count() or 1
    quota = cgroup_cpu_quota()
    if quota:
        usable = min(usable, quota)
    try:
        jobs = requested or int(os.environ.get("MAX_JOBS") or 0) or usable
    except ValueError:
        raise ValueError("MAX_JOBS must be an integer.") from None
    return max(1, min(jobs, usable))


def maca_version():
    """Return the SDK version that setup.py stamps into the backend wheel."""
    if os.environ.get("MACA_AI_VERSION"):
        return os.environ["MACA_AI_VERSION"]
    try:
        with open(
            Path(os.environ["MACA_PATH"]) / "Version.txt", encoding="utf-8"
        ) as stream:
            return stream.readline().strip().split(":")[-1] or None
    except (KeyError, OSError):
        return None


def build_host(jobs):
    """Describe the runtime the wheels are built against."""
    return {
        "torch": version("torch"),
        "maca": maca_version(),
        "arch": target_arch(),
        "jobs": jobs,
    }


def build_environment(jobs, provider):
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("SETUPTOOLS_SCM_PRETEND_") or name in {
            "VLLM_VERSION_OVERRIDE",
            "VLLM_PRECOMPILED_WHEEL_LOCATION",
            "VLLM_PRECOMPILED_WHEEL_COMMIT",
            "VLLM_RS_BUILD_VERSION",
            "PYTHONPATH",
        }:
            env.pop(name)
    env.update(
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="",
        MACA_VISIBLE_DEVICES="",
        MAX_JOBS=str(jobs),
        CMAKE_BUILD_PARALLEL_LEVEL=str(jobs),
        USE_PRECOMPILED_KERNEL=PROVIDERS[provider],
        VLLM_USE_PRECOMPILED="0",
        VLLM_USE_PRECOMPILED_RUST="0",
        VLLM_DOCKER_BUILD_CONTEXT="0",
        VLLM_REQUIRE_RUST_FRONTEND="0",
    )
    arch = target_arch()
    if arch:
        env["CUCC_TARGETS"] = arch
    return env


def build(output, jobs=None, provider=None, runtime_id=None):
    info = plan(provider, runtime_id)
    require_build_environment(info)
    if git("status", "--porcelain"):
        raise ValueError("Commit changes before building from the checkout.")
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Choose a wheel output directory outside the checkout.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("The wheel output directory must be new or empty.")
    output.mkdir(parents=True, exist_ok=True)
    jobs = resolve_jobs(jobs)
    runtime = info["runtime"]
    if runtime["status"] != "validated":
        print(
            f"kernvane: runtime {runtime['id']!r} is {runtime['status']}; "
            "do not report measurements from this build.",
            file=sys.stderr,
        )
    env = build_environment(jobs, info["provider"])
    info["environment"] = build_host(jobs)
    with tempfile.TemporaryDirectory(prefix=".kernvane-", dir=output) as temp:
        paths = Path(temp)
        source, staged = paths / "source", paths / "wheels"
        staged.mkdir()
        export_source(source, paths / "source.tar")
        if runtime["status"] != "validated":
            strip_private_requirements(source)
        subprocess.run(
            wheel_command(source / "engine", staged),
            env=env
            | {
                "VLLM_TARGET_DEVICE": "empty",
                "VLLM_VERSION_OVERRIDE": info["engine_version"],
            },
            check=True,
        )
        subprocess.run(
            wheel_command(source, staged),
            env=env
            | {
                "VLLM_TARGET_DEVICE": "cuda",
                "SETUPTOOLS_SCM_PRETEND_VERSION": info["backend_version_base"],
            },
            check=True,
        )
        wheels = sorted(staged.glob("*.whl"))
        for prefix in ("vllm-", "vllm_metax-"):
            if sum(p.name.startswith(prefix) for p in wheels) != 1:
                raise ValueError(f"Expected exactly one wheel starting with {prefix}")
        if len(wheels) != 2:
            raise ValueError("Unexpected extra wheels.")
        for wheel in wheels:
            with wheel.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            info.setdefault("wheels", {})[wheel.name] = digest
        for wheel in wheels:
            wheel.rename(output / wheel.name)
    (output / "build.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def is_private(line):
    return any(marker in line.lower() for marker in PRIVATE_MARKERS)


def require_image_runtime():
    """Fail unless this Python can see the MetaX Torch of the image."""
    try:
        release = version("torch")
    except PackageNotFoundError:
        release = ""
    if not is_private(release):
        raise ValueError("Use the image Python that provides the MetaX Torch runtime.")


def public_requirements(path=REQUIREMENTS / "maca.txt"):
    """Yield the requirement lines that do not name a private wheel."""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.startswith("-r "):
            included = path.parent / line[3:].strip()
            if included.name != PRIVATE_REQUIREMENTS:
                yield from public_requirements(included)
        elif line and not is_private(line):
            yield line


def strip_private_requirements(root):
    """Drop the private-wheel pins from an exported copy of the requirements."""
    paths = [root / "pyproject.toml", *sorted((root / "requirements").glob("*.txt"))]
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = [
            line
            for line in lines
            if not is_private(line) and PRIVATE_REQUIREMENTS not in line
        ]
        if kept != lines:
            path.write_text("".join(kept), encoding="utf-8")


def private_wheel_names():
    """Return the names of the private wheels listed in the private requirements."""
    text = (REQUIREMENTS / PRIVATE_REQUIREMENTS).read_text(encoding="utf-8")
    return [
        match.group(0)
        for line in text.splitlines()
        if (
            match := re.match(
                r"[A-Za-z0-9][A-Za-z0-9._-]*", line.split("#", 1)[0].strip()
            )
        )
    ]


def installed_private_wheels():
    """Return {canonical name: pin} for the private wheels visible to this Python."""
    listed = {canonical(name) for name in private_wheel_names()}
    pins: dict[str, str] = {}
    for dist in distributions():
        name, release = dist.metadata["Name"], dist.version
        if name and (is_private(release) or canonical(name) in listed):
            pins.setdefault(canonical(name), f"{name}=={release}")
    return pins


def write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_env(target):
    """Create an isolated environment that reuses the private wheels of this image."""
    require_image_runtime()
    target = target.resolve()
    if target.exists():
        raise ValueError("Choose a new environment directory.")
    subprocess.check_call(
        [sys.executable, "-m", "venv", "--system-site-packages", str(target)]
    )
    pins = sorted(installed_private_wheels().values(), key=str.lower)
    write_lines(target / CONSTRAINTS, pins)
    return target / CONSTRAINTS


def missing_private_wheels(pins):
    """Return the listed private wheels that this Python cannot see."""
    return sorted(name for name in private_wheel_names() if canonical(name) not in pins)


def deps(provider=None, output=None, dry_run=False):
    """Install the public runtime and build dependencies, keeping private wheels."""
    require_image_runtime()
    provider = plan(provider)["provider"]
    pins = installed_private_wheels()
    gaps = missing_private_wheels(pins)
    if provider == "precompiled" and "mcoplib" in gaps:
        raise ValueError(
            "The precompiled provider needs the image mcoplib package; "
            "use --provider source or the image runtime."
        )
    output = output or Path(tempfile.mkdtemp(prefix="kernvane-deps-"))
    output.mkdir(parents=True, exist_ok=True)
    runtime = output / "requirements.txt"
    build = output / "build-requirements.txt"
    write_lines(output / "constraints.txt", sorted(pins.values(), key=str.lower))
    write_lines(runtime, public_requirements())
    write_lines(build, public_requirements(REQUIREMENTS / "build.txt"))
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-c",
        str(output / "constraints.txt"),
        "-r",
        str(runtime),
        "-r",
        str(build),
    ]
    if gaps:
        print(
            f"kernvane: not provided by this image (validation gaps): "
            f"{', '.join(gaps)}",
            file=sys.stderr,
        )
    if dry_run:
        return command
    subprocess.run(command, check=True)
    return command


def _load_mooncake_helper():
    import importlib.util

    helper_path = Path(__file__).resolve().parent / "mooncake_pd_store.py"
    spec = importlib.util.spec_from_file_location(
        "kernvane_mooncake_store", helper_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load Mooncake helper from {helper_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _infer_tp_size(extra: list[str]) -> int:
    for idx, tok in enumerate(extra):
        if tok in ("-tp", "--tensor-parallel-size") and idx + 1 < len(extra):
            try:
                return max(1, int(extra[idx + 1]))
            except ValueError:
                return 1
        if tok.startswith("--tensor-parallel-size="):
            try:
                return max(1, int(tok.split("=", 1)[1]))
            except ValueError:
                return 1
    return 1


def _has_cli_flag(extra: list[str], *flags: str) -> bool:
    for tok in extra:
        for flag in flags:
            if tok == flag or tok.startswith(flag + "="):
                return True
    return False


def _wait_tcp_port(port: int, proc: subprocess.Popen, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"mooncake_master exited early with code {proc.returncode}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for mooncake_master on 127.0.0.1:{port}")


def serve(args):
    info = plan(args.provider)
    if version("vllm") != info["engine_version"] or not version(
        "vllm-metax"
    ).startswith(info["backend_version_base"] + "."):
        raise ValueError("Install both Kernvane wheels built from this checkout.")
    extra = args.extra[1:] if args.extra[:1] == ["--"] else list(args.extra)
    env = os.environ | {"USE_PRECOMPILED_KERNEL": PROVIDERS[info["provider"]]}
    env.pop("VLLM_PLUGINS", None)

    mooncake_dram_gb = getattr(args, "mooncake_dram_gb", None)
    if mooncake_dram_gb is None:
        os.execve(
            sys.executable,
            [
                sys.executable,
                "-I",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                args.model,
                "--host",
                args.host,
                "--port",
                str(args.port),
                *extra,
            ],
            env,
        )
        return

    if _has_cli_flag(extra, "--kv-transfer-config"):
        raise ValueError(
            "Do not pass --kv-transfer-config together with --mooncake-dram-gb."
        )
    if _has_cli_flag(extra, "--no-enable-prefix-caching"):
        raise ValueError(
            "--mooncake-dram-gb requires prefix caching; remove --no-enable-prefix-caching."
        )

    mc = _load_mooncake_helper()
    tp_size = _infer_tp_size(extra)
    master_port = getattr(args, "mooncake_master_port", 50151)
    metrics_port = getattr(args, "mooncake_metrics_port", 19003)
    buffer_size = getattr(args, "mooncake_buffer_size", "8GB")
    protocol = getattr(args, "mooncake_protocol", "tcp")

    runtime_info = mc.check_mooncake_runtime(
        mooncake_dram_gb, tp_size, local_buffer_size=buffer_size
    )
    store_cfg = mc.local_dram_store(
        master_port,
        mooncake_dram_gb,
        local_buffer_size=buffer_size,
        protocol=protocol,
    )
    master_cmd = mc.master_command(
        master_port,
        metrics_port,
        master_bin=runtime_info["master_bin"],
    )

    extra_flags = list(extra)
    if not _has_cli_flag(extra_flags, "--enable-prefix-caching"):
        extra_flags.append("--enable-prefix-caching")
    extra_flags.extend(
        [
            "--kv-transfer-config",
            json.dumps(mc.standalone_store_connector()),
        ]
    )

    with tempfile.TemporaryDirectory(prefix="kernvane-mooncake-") as tmpdir:
        cfg_path = Path(tmpdir) / "mooncake_store.json"
        cfg_path.write_text(json.dumps(store_cfg, indent=2) + "\n", encoding="utf-8")
        env["MOONCAKE_CONFIG_PATH"] = str(cfg_path)

        master_proc = subprocess.Popen(master_cmd, env=env)
        vllm_proc: subprocess.Popen | None = None

        def _forward_signal(signum, _frame):
            if vllm_proc is not None and vllm_proc.poll() is None:
                vllm_proc.send_signal(signum)

        prev_term = signal.signal(signal.SIGTERM, _forward_signal)
        prev_int = signal.signal(signal.SIGINT, _forward_signal)
        try:
            _wait_tcp_port(master_port, master_proc)
            vllm_cmd = [
                sys.executable,
                "-I",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                args.model,
                "--host",
                args.host,
                "--port",
                str(args.port),
                *extra_flags,
            ]
            vllm_proc = subprocess.Popen(vllm_cmd, env=env)
            rc = vllm_proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, vllm_cmd)
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
            if vllm_proc is not None and vllm_proc.poll() is None:
                vllm_proc.terminate()
                try:
                    vllm_proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    vllm_proc.kill()
            if master_proc.poll() is None:
                master_proc.terminate()
                try:
                    master_proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    master_proc.kill()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser(
        "plan", help="Show checked-out sources and wheel versions."
    )
    plan_parser.add_argument("--runtime", help="Runtime to select from the lock.")
    build_parser = sub.add_parser(
        "build", help="Build both wheels from tracked sources."
    )
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument(
        "--jobs",
        type=int,
        help="Build jobs. Defaults to MAX_JOBS or the cgroup CPU quota.",
    )
    build_parser.add_argument("--runtime", help="Runtime to select from the lock.")
    env_parser = sub.add_parser(
        "env", help="Create an environment over this image runtime."
    )
    env_parser.add_argument("--output", type=Path, required=True)
    deps_parser = sub.add_parser(
        "deps", help="Install the public runtime and build dependencies."
    )
    deps_parser.add_argument("--output", type=Path, help="Directory for the pip files.")
    deps_parser.add_argument("--dry-run", action="store_true")
    serve_parser = sub.add_parser(
        "serve", help="Serve using wheels from this checkout."
    )
    serve_parser.add_argument("--model", required=True)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--mooncake-dram-gb",
        type=int,
        default=None,
        help=(
            "Enable host-local Mooncake DRAM L2 Prefix Store with this many GB "
            "per TP worker (manages mooncake_master automatically)."
        ),
    )
    serve_parser.add_argument(
        "--mooncake-master-port",
        type=int,
        default=50151,
        help="Loopback RPC port for managed mooncake_master (default: 50151).",
    )
    serve_parser.add_argument(
        "--mooncake-metrics-port",
        type=int,
        default=19003,
        help="Metrics port for managed mooncake_master (default: 19003).",
    )
    serve_parser.add_argument(
        "--mooncake-buffer-size",
        default="8GB",
        help="Per-worker Mooncake local_buffer_size (default: 8GB for 512K).",
    )
    serve_parser.add_argument(
        "--mooncake-protocol",
        choices=("tcp", "rdma"),
        default="tcp",
        help="Mooncake transfer protocol (default: tcp).",
    )
    serve_parser.add_argument("extra", nargs=argparse.REMAINDER)
    for parser in (plan_parser, build_parser, serve_parser, deps_parser):
        parser.add_argument("--provider", choices=PROVIDERS)
    args = cli.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(plan(args.provider, args.runtime), indent=2))
        elif args.command == "build":
            if args.jobs is not None and args.jobs < 1:
                raise ValueError("--jobs must be positive.")
            build(args.output, args.jobs, args.provider, args.runtime)
        elif args.command == "env":
            create_env(args.output)
        elif args.command == "deps":
            deps(args.provider, args.output, args.dry_run)
        else:
            serve(args)
    except (
        OSError,
        PackageNotFoundError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        cli.exit(2, f"kernvane: {exc}\n")


if __name__ == "__main__":
    main()
