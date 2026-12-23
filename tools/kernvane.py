# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""Plan, build, or start the bundled Kernvane serving stack."""

import argparse
import contextlib
import hashlib
import importlib.metadata as importlib_metadata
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
import tomllib
import uuid
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "kernvane.lock.json"
REQUIREMENTS = ROOT / "requirements"
KERNELS_PACKAGE = ROOT / "packages" / "kernvane-kernels"
PRIVATE_REQUIREMENTS = "maca_private.txt"
CONSTRAINTS = "kernvane-constraints.txt"
PROVIDERS = {"precompiled": "1", "source": "0"}
PRIVATE_MARKERS = ("+metax", "+maca")
EXPERIMENT_LOG = ROOT / "docs" / "developing" / "experiments.jsonl"
EXPERIMENT_VERDICTS = ("keep", "drop", "blocked", "wip")
ENV_FINGERPRINT_PACKAGES = (
    "torch",
    "vllm",
    "vllm-metax",
    "kernvane-kernels",
    "mcoplib",
    "triton",
)
PRIVATE_LEAK_PATTERNS = (
    (
        "private IPv4 address",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "local filesystem path",
        re.compile(r"(?<!\w)/(?:Users|home|workspace|data|root)/[^\s\"']+"),
    ),
)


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


def kernels_base_version(pyproject: Path = KERNELS_PACKAGE / "pyproject.toml") -> str:
    """Read the base version from packages/kernvane-kernels/pyproject.toml."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def stamp_kernels_version(pkg_root: Path, kernels_version: str) -> None:
    """Stamp the checkout commit version into an exported kernvane-kernels copy."""
    pyproject = pkg_root / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    updated, count = re.subn(
        r'(?m)^(version\s*=\s*)"[^"]+"',
        rf'\1"{kernels_version}"',
        text,
        count=1,
    )
    if count != 1:
        raise ValueError(f"Could not stamp version in {pyproject}.")
    pyproject.write_text(updated, encoding="utf-8")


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
        "kernels_version": f"{kernels_base_version()}+{suffix}",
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
        kernels_src = source / "packages" / "kernvane-kernels"
        stamp_kernels_version(kernels_src, info["kernels_version"])
        subprocess.run(
            wheel_command(kernels_src, staged),
            env=env,
            check=True,
        )
        wheels = sorted(staged.glob("*.whl"))
        expected_prefixes = ("vllm-", "vllm_metax-", "kernvane_kernels-")
        for prefix in expected_prefixes:
            if sum(p.name.startswith(prefix) for p in wheels) != 1:
                raise ValueError(f"Expected exactly one wheel starting with {prefix}")
        if len(wheels) != len(expected_prefixes):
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


def _get_cli_flag_value(extra: list[str], *flags: str) -> str | None:
    value: str | None = None
    for idx, tok in enumerate(extra):
        for flag in flags:
            if tok == flag and idx + 1 < len(extra):
                value = extra[idx + 1]
            elif tok.startswith(flag + "="):
                value = tok.split("=", 1)[1]
    return value


def _strip_expandable_segments(env: dict[str, str]) -> list[str]:
    """Remove expandable_segments from PyTorch alloc env vars for Mooncake."""
    changed: list[str] = []
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        raw = env.get(var)
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        kept = [p for p in parts if not p.lower().startswith("expandable_segments:")]
        if len(kept) != len(parts):
            changed.append(var)
            if kept:
                env[var] = ",".join(kept)
            else:
                env.pop(var, None)
    return changed


SERVE_PROFILES: dict[str, dict[str, object]] = {
    "sage21-agent-tp8": {
        "description": (
            "Single-node 8x C550 interactive / coding-agent serving "
            "(512K INT8 656B KV, 4096 chunk, dynamic MTP k=4/3, 1.49M HBM KV)."
        ),
        "env_defaults": {"KERNVANE_SAGE21_INT8_KV_656": "1"},
        "mem_util": "0.90",
        "mooncake_mem_util": "0.88",
        "flags": [
            (("-tp", "--tensor-parallel-size"), ["--tensor-parallel-size", "8"]),
            (("--trust-remote-code",), ["--trust-remote-code"]),
            (("--max-model-len",), ["--max-model-len", "524288"]),
            (("--block-size",), ["--block-size", "256"]),
            (("--kv-cache-dtype",), ["--kv-cache-dtype", "fp8_ds_mla"]),
            (("--max-num-batched-tokens",), ["--max-num-batched-tokens", "4096"]),
            (("--max-num-active-seqs",), ["--max-num-active-seqs", "16"]),
            (
                ("--speculative-config",),
                [
                    "--speculative-config",
                    json.dumps(
                        {
                            "method": "mtp",
                            "num_speculative_tokens": 4,
                            "num_speculative_tokens_per_batch_size": [
                                [1, 4, 4],
                                [5, 16, 3],
                            ],
                        },
                        separators=(",", ":"),
                    ),
                ],
            ),
            (
                ("--compilation-config",),
                [
                    "--compilation-config",
                    json.dumps(
                        {"cudagraph_mode": "FULL_DECODE_ONLY"},
                        separators=(",", ":"),
                    ),
                ],
            ),
            (
                (
                    "--enable-prefix-caching",
                    "--no-enable-prefix-caching",
                    "--disable-prefix-caching",
                ),
                ["--enable-prefix-caching"],
            ),
            (
                ("--prefix-cache-retention-interval",),
                ["--prefix-cache-retention-interval", "1280"],
            ),
            (("--async-scheduling", "--no-async-scheduling"), ["--async-scheduling"]),
            (
                ("--disable-log-requests", "--enable-log-requests"),
                ["--disable-log-requests"],
            ),
            (
                ("--disable-uvicorn-access-log", "--enable-uvicorn-access-log"),
                ["--disable-uvicorn-access-log"],
            ),
        ],
    },
    "sage21-agent-tp8-fast": {
        "description": (
            "High-speed 8x C550 coding-agent serving with CUDAGraph-aligned "
            "Adaptive-K MTP (tiers=3,4,7, max_k=7, gamma=0.13, prior_p=0.60) "
            "for ~25% faster file/config edits with zero novel-code penalty."
        ),
        "env_defaults": {
            "KERNVANE_SAGE21_INT8_KV_656": "1",
            "VLLM_METAX_ADAPTIVE_K": "1",
            "VLLM_METAX_ADAPTIVE_K_TIERS": "3,4,7",
            "VLLM_METAX_ADAPTIVE_K_MAX_BS": "8",
            "VLLM_METAX_ADAPTIVE_K_GAMMA": "0.13",
            "VLLM_METAX_ADAPTIVE_K_PRIOR_P": "0.60",
        },
        "mem_util": "0.90",
        "mooncake_mem_util": "0.88",
        "flags": [
            (("-tp", "--tensor-parallel-size"), ["--tensor-parallel-size", "8"]),
            (("--trust-remote-code",), ["--trust-remote-code"]),
            (("--max-model-len",), ["--max-model-len", "524288"]),
            (("--block-size",), ["--block-size", "256"]),
            (("--kv-cache-dtype",), ["--kv-cache-dtype", "fp8_ds_mla"]),
            (("--max-num-batched-tokens",), ["--max-num-batched-tokens", "4096"]),
            (("--max-num-active-seqs",), ["--max-num-active-seqs", "16"]),
            (
                ("--speculative-config",),
                [
                    "--speculative-config",
                    json.dumps(
                        {
                            "method": "mtp",
                            "num_speculative_tokens": 7,
                            "num_speculative_tokens_per_batch_size": [
                                [1, 4, 4],
                                [5, 16, 3],
                            ],
                        },
                        separators=(",", ":"),
                    ),
                ],
            ),
            (
                ("--compilation-config",),
                [
                    "--compilation-config",
                    json.dumps(
                        {"cudagraph_mode": "FULL_DECODE_ONLY"},
                        separators=(",", ":"),
                    ),
                ],
            ),
            (
                (
                    "--enable-prefix-caching",
                    "--no-enable-prefix-caching",
                    "--disable-prefix-caching",
                ),
                ["--enable-prefix-caching"],
            ),
            (
                ("--prefix-cache-retention-interval",),
                ["--prefix-cache-retention-interval", "1280"],
            ),
            (("--async-scheduling", "--no-async-scheduling"), ["--async-scheduling"]),
            (
                ("--disable-log-requests", "--enable-log-requests"),
                ["--disable-log-requests"],
            ),
            (
                ("--disable-uvicorn-access-log", "--enable-uvicorn-access-log"),
                ["--disable-uvicorn-access-log"],
            ),
        ],
    },
    "sage21-prefill-tp8": {
        "description": (
            "Disaggregated Prefill-only or offline batch 8x C550 serving "
            "(512K INT8 656B KV, 16384 chunk for maximum cold prefill throughput)."
        ),
        "env_defaults": {"KERNVANE_SAGE21_INT8_KV_656": "1"},
        "mem_util": "0.85",
        "mooncake_mem_util": "0.85",
        "flags": [
            (("-tp", "--tensor-parallel-size"), ["--tensor-parallel-size", "8"]),
            (("--trust-remote-code",), ["--trust-remote-code"]),
            (("--max-model-len",), ["--max-model-len", "524288"]),
            (("--block-size",), ["--block-size", "256"]),
            (("--kv-cache-dtype",), ["--kv-cache-dtype", "fp8_ds_mla"]),
            (("--max-num-batched-tokens",), ["--max-num-batched-tokens", "16384"]),
            (
                ("--compilation-config",),
                [
                    "--compilation-config",
                    json.dumps(
                        {"cudagraph_mode": "FULL_DECODE_ONLY"},
                        separators=(",", ":"),
                    ),
                ],
            ),
            (
                (
                    "--enable-prefix-caching",
                    "--no-enable-prefix-caching",
                    "--disable-prefix-caching",
                ),
                ["--enable-prefix-caching"],
            ),
            (("--async-scheduling", "--no-async-scheduling"), ["--async-scheduling"]),
            (
                ("--disable-log-requests", "--enable-log-requests"),
                ["--disable-log-requests"],
            ),
            (
                ("--disable-uvicorn-access-log", "--enable-uvicorn-access-log"),
                ["--disable-uvicorn-access-log"],
            ),
        ],
    },
}


def apply_serve_profile(
    profile_name: str | None,
    extra: list[str],
    env: dict[str, str],
    *,
    mooncake_dram_gb: int | None = None,
    cpu_offload_gb: int | None = None,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Expand a named serve profile into CLI flags and env defaults.

    User-supplied flags in ``extra`` and environment variables in ``env`` always
    take precedence over profile defaults. Returns ``(flags, env, added_env)``.
    """
    resolved_env = dict(env)
    added_env: dict[str, str] = {}
    prefix_flags: list[str] = []

    if profile_name is not None:
        if profile_name not in SERVE_PROFILES:
            known = ", ".join(sorted(SERVE_PROFILES))
            raise ValueError(
                f"Unknown serve profile {profile_name!r}. Known profiles: {known}"
            )
        spec = SERVE_PROFILES[profile_name]
        env_defaults: dict[str, str] = spec["env_defaults"]  # type: ignore[assignment]
        for key, val in env_defaults.items():
            if key not in resolved_env:
                resolved_env[key] = val
                added_env[key] = val

        flag_specs: list[tuple[tuple[str, ...], list[str]]] = spec["flags"]  # type: ignore[assignment]
        for aliases, tokens in flag_specs:
            if not _has_cli_flag(extra, *aliases):
                prefix_flags.extend(tokens)

        if not _has_cli_flag(extra, "--gpu-memory-utilization"):
            util = (
                spec["mooncake_mem_util"]
                if (mooncake_dram_gb is not None or cpu_offload_gb is not None)
                else spec["mem_util"]
            )
            prefix_flags.extend(["--gpu-memory-utilization", str(util)])

    resolved_extra = [*prefix_flags, *extra]

    if profile_name is not None and profile_name.startswith("sage21-"):
        kv_dtype = _get_cli_flag_value(resolved_extra, "--kv-cache-dtype")
        blk = _get_cli_flag_value(resolved_extra, "--block-size")
        if kv_dtype == "fp8_ds_mla" and blk is not None and blk != "256":
            raise ValueError(
                f"Profile {profile_name!r} with --kv-cache-dtype fp8_ds_mla "
                f"requires --block-size 256 (got {blk!r}; non-256 values fail "
                "mcDeepGemm page alignment on Sage21)."
            )
        ret = _get_cli_flag_value(resolved_extra, "--prefix-cache-retention-interval")
        if kv_dtype == "fp8_ds_mla" and ret is not None:
            try:
                ret_int = int(ret)
            except ValueError as exc:
                raise ValueError(
                    f"Profile {profile_name!r} requires integer "
                    f"--prefix-cache-retention-interval (got {ret!r})."
                ) from exc
            if ret_int < 0 or (ret_int % 1280) != 0:
                raise ValueError(
                    f"Profile {profile_name!r} requires --prefix-cache-retention-interval "
                    f"to be a non-negative multiple of the 1280-token Mamba-aligned "
                    f"block size (got {ret!r}; valid examples: 0, 1280, 5120, 10240)."
                )

    if mooncake_dram_gb is not None:
        _strip_expandable_segments(resolved_env)

    return resolved_extra, resolved_env, added_env


KV_POLICIES = ("off", "auto", "strict", "lossless", "max-cap")


def _import_state_tuner():
    try:
        from kernvane_kernels.runtime import state_tuner

        return state_tuner
    except ImportError:
        pkg_dir = str(KERNELS_PACKAGE)
        if pkg_dir not in sys.path:
            sys.path.insert(0, pkg_dir)
        from kernvane_kernels.runtime import state_tuner

        return state_tuner


def apply_kv_policy(
    kv_policy: str,
    model_path: str,
    extra: list[str],
    env: dict[str, str],
    added_env: dict[str, str],
    *,
    workload_path: Path | None = None,
    user_extra: list[str] | None = None,
    user_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], dict[str, str], dict[str, object] | None]:
    """Resolve and apply an automatic KV/state layout policy via ``state_tuner``.

    Explicit user flags in ``user_extra`` and variables in ``user_env`` always
    take precedence over policy recommendations.
    """
    if kv_policy not in KV_POLICIES:
        known = ", ".join(KV_POLICIES)
        raise ValueError(f"Unknown --kv-policy {kv_policy!r}. Choose from: {known}")
    if kv_policy == "off":
        return list(extra), dict(env), dict(added_env), None

    st = _import_state_tuner()
    sig = st.ModelSignature.from_model_dir(model_path)
    hw = st.HardwareCaps.detect()
    tp_size = _infer_tp_size(extra)

    tier = "lossless" if kv_policy == "auto" else kv_policy
    workload = st.WorkloadEnvelope(tp_size=tp_size)
    if workload_path is not None:
        data = json.loads(workload_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("workload"), dict):
            raise ValueError("Expected a tune-state report with a workload object")
        workload = st.WorkloadEnvelope(**data["workload"])
        if workload.tp_size != tp_size:
            raise ValueError("--kv-workload TP must match the serving TP")
    report = st.load_or_recommend(sig, hw, workload, tier)

    rec = report.get("recommended")
    if not isinstance(rec, dict):
        return (
            list(extra),
            dict(env),
            dict(added_env),
            {
                "policy": kv_policy,
                "plugin": None,
                "status": "NO_MATCH",
            },
        )

    # A policy describes one complete, calibrated layout. Never mix a
    # different manual block size, state dtype or shield mode with its claims.
    flags = user_extra if user_extra is not None else extra
    protected_env = user_env if user_env is not None else env
    cli = rec["cli_flags"]
    pairs = dict(zip(cli[::2], cli[1::2], strict=True))
    conflicts = [
        key
        for key, value in rec["env_flags"].items()
        if key in protected_env and protected_env[key] != value
    ]
    for flag, value in pairs.items():
        current = _get_cli_flag_value(extra, flag)
        if current is not None and current != value:
            conflicts.append(flag)
    if sig.attn_family == "gqa" and _get_cli_flag_value(
        extra, "--kv-cache-dtype"
    ) not in (None, "auto", "bfloat16"):
        conflicts.append("--kv-cache-dtype")
    if _get_cli_flag_value(extra, "--dtype") not in (None, "auto", "bfloat16", "bf16"):
        conflicts.append("--dtype")
    if conflicts:
        # Report actual settings, not the estimates for the discarded proposal.
        return (
            list(extra),
            dict(env),
            dict(added_env),
            {
                "policy": kv_policy,
                "status": "OVERRIDDEN",
                "plugin": None,
                "proposed_plugin": rec["plugin"],
                "overrides": conflicts,
                "block_size": _get_cli_flag_value(extra, "--block-size"),
                "linear_state_dtype": _get_cli_flag_value(
                    extra, "--mamba-ssm-cache-dtype"
                ),
            },
        )

    resolved_env = dict(env)
    resolved_added = dict(added_env)
    for key, val in rec["env_flags"].items():
        if key not in protected_env:
            resolved_env[key] = val
            resolved_added[key] = val
    resolved_extra = list(extra)
    for flag, value in pairs.items():
        if not _has_cli_flag(flags, flag) and not _has_cli_flag(resolved_extra, flag):
            resolved_extra.extend([flag, value])
    summary: dict[str, object] = {
        "policy": kv_policy,
        "quality_tier": tier,
        "status": "APPLIED",
        **{
            key: rec[key]
            for key in (
                "plugin",
                "linear_state_dtype",
                "block_size",
                "mamba_pad_pct",
                "max_kv_tokens",
                "l1_source",
                "l2_source",
                "l3_source",
            )
        },
    }
    return resolved_extra, resolved_env, resolved_added, summary


def build_native_offload_transfer_config(
    cpu_offload_gb: int,
    *,
    tiering_fs_dir: str | Path | None = None,
    eviction_policy: str = "lru",
    store_threshold: int = 0,
    engine_id: str | None = None,
) -> dict[str, object]:
    """Build vLLM ``--kv-transfer-config`` for native ``OffloadingConnector``.

    Uses ``CPUOffloadingSpec`` when ``tiering_fs_dir`` is omitted, or
    ``TieringOffloadingSpec`` with a local/shared filesystem secondary tier
    when ``tiering_fs_dir`` is set.
    """
    if cpu_offload_gb < 1:
        raise ValueError("--cpu-offload-gb must be a positive integer.")
    if eviction_policy not in ("lru", "arc"):
        raise ValueError(
            f"--offload-eviction-policy must be 'lru' or 'arc' (got {eviction_policy!r})."
        )
    if store_threshold < 0:
        raise ValueError("--offload-store-threshold must be non-negative.")
    if tiering_fs_dir is not None and store_threshold >= 2:
        raise ValueError(
            "--offload-store-threshold >= 2 is not supported with --tiering-fs-dir "
            "(TieringOffloadingSpec)."
        )

    cpu_bytes = int(cpu_offload_gb) * (1024**3)
    extra_cfg: dict[str, object] = {
        "cpu_bytes_to_use": cpu_bytes,
        "eviction_policy": eviction_policy,
    }
    if tiering_fs_dir is not None:
        extra_cfg["spec_name"] = "TieringOffloadingSpec"
        extra_cfg["secondary_tiers"] = [
            {
                "type": "fs",
                "root_dir": str(Path(tiering_fs_dir)),
                "n_read_threads": 16,
                "n_write_threads": 16,
            }
        ]
    else:
        extra_cfg["spec_name"] = "CPUOffloadingSpec"
        if store_threshold > 0:
            extra_cfg["store_threshold"] = store_threshold

    cfg: dict[str, object] = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra_cfg,
    }
    if engine_id is not None:
        cfg["engine_id"] = engine_id
    return cfg


def _check_offload_shm_capacity(
    cpu_offload_gb: int, shm_dir: Path = Path("/dev/shm")
) -> None:
    """Verify /dev/shm has enough free space for the shared offload region."""
    if not shm_dir.is_dir():
        return
    required = int(cpu_offload_gb) * (1024**3)
    free_bytes = shutil.disk_usage(shm_dir).free
    if free_bytes < required:
        free_gib = free_bytes / (1024**3)
        raise ValueError(
            f"--cpu-offload-gb {cpu_offload_gb} requires {cpu_offload_gb} GiB "
            f"in {shm_dir}, but only {free_gib:.1f} GiB is available. "
            "Lower --cpu-offload-gb or expand /dev/shm."
        )


def _cleanup_offload_shm(engine_id: str, shm_dir: Path = Path("/dev/shm")) -> int:
    """Remove any orphaned /dev/shm/vllm_offload_<engine_id>.mmap* files."""
    if not engine_id or not shm_dir.is_dir():
        return 0
    removed = 0
    for path in shm_dir.glob(f"vllm_offload_{engine_id}.mmap*"):
        with contextlib.suppress(FileNotFoundError, OSError):
            path.unlink()
            removed += 1
    return removed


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


def _warn_if_kernels_unavailable(info: dict[str, object]) -> None:
    """Warn on stderr if kernvane-kernels is missing or mismatched."""
    if os.environ.get("KERNVANE_KERNELS_ENABLE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return
    try:
        installed = importlib_metadata.version("kernvane-kernels")
    except PackageNotFoundError:
        print(
            "kernvane: warning: kernvane-kernels is not installed; "
            "C550 fused KDA/TopK kernels are disabled. "
            "Install kernvane_kernels-*.whl from the built wheel directory.",
            file=sys.stderr,
        )
        return
    expected = info.get("kernels_version")
    if expected and installed != expected:
        print(
            f"kernvane: warning: kernvane-kernels=={installed} does not match "
            f"checkout version {expected}.",
            file=sys.stderr,
        )


def serve(args):
    info = plan(args.provider)
    dry_run = getattr(args, "dry_run", False)
    if not dry_run:
        if version("vllm") != info["engine_version"] or not version(
            "vllm-metax"
        ).startswith(info["backend_version_base"] + "."):
            raise ValueError("Install both Kernvane wheels built from this checkout.")
        _warn_if_kernels_unavailable(info)
    raw_extra = args.extra[1:] if args.extra[:1] == ["--"] else list(args.extra)
    base_env = os.environ | {"USE_PRECOMPILED_KERNEL": PROVIDERS[info["provider"]]}
    if not base_env.get("MACA_CLANG_PATH"):
        maca_clang = (
            Path(base_env.get("MACA_PATH") or "/opt/maca") / "mxgpu_llvm" / "bin"
        )
        if maca_clang.is_dir():
            base_env["MACA_CLANG_PATH"] = str(maca_clang)
    base_env.pop("VLLM_PLUGINS", None)

    profile_name = getattr(args, "profile", None)
    mooncake_dram_gb = getattr(args, "mooncake_dram_gb", None)
    cpu_offload_gb = getattr(args, "cpu_offload_gb", None)
    tiering_fs_dir = getattr(args, "tiering_fs_dir", None)
    offload_eviction_policy = getattr(args, "offload_eviction_policy", "lru")
    offload_store_threshold = getattr(args, "offload_store_threshold", 0)

    if tiering_fs_dir is not None and cpu_offload_gb is None:
        raise ValueError("--tiering-fs-dir requires --cpu-offload-gb to be set.")
    if mooncake_dram_gb is not None and (
        cpu_offload_gb is not None or tiering_fs_dir is not None
    ):
        raise ValueError(
            "Do not combine --mooncake-dram-gb with --cpu-offload-gb/--tiering-fs-dir; "
            "choose one KV offload backend."
        )

    extra, env, added_env = apply_serve_profile(
        profile_name,
        raw_extra,
        base_env,
        mooncake_dram_gb=mooncake_dram_gb,
        cpu_offload_gb=cpu_offload_gb,
    )
    kv_policy = getattr(args, "kv_policy", "off")
    extra, env, added_env, kv_policy_summary = apply_kv_policy(
        kv_policy,
        args.model,
        extra,
        env,
        added_env,
        user_extra=raw_extra,
        workload_path=getattr(args, "kv_workload", None),
        user_env=base_env,
    )

    if mooncake_dram_gb is None and cpu_offload_gb is None:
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
            *extra,
        ]
        if dry_run:
            payload: dict[str, object] = {
                "profile": profile_name,
                "env_overrides": added_env,
                "vllm_cmd": vllm_cmd,
            }
            if kv_policy_summary is not None:
                payload["kv_policy"] = kv_policy_summary
            print(json.dumps(payload, indent=2))
            return
        os.execve(sys.executable, vllm_cmd, env)
        return

    if cpu_offload_gb is not None:
        if _has_cli_flag(extra, "--kv-transfer-config"):
            raise ValueError(
                "Do not pass --kv-transfer-config together with --cpu-offload-gb."
            )
        if _has_cli_flag(extra, "--no-enable-prefix-caching"):
            raise ValueError(
                "--cpu-offload-gb requires prefix caching; remove --no-enable-prefix-caching."
            )
        tp_size = _infer_tp_size(extra)
        engine_id = f"kernvane-offload-{uuid.uuid4().hex[:12]}"
        transfer_cfg = build_native_offload_transfer_config(
            cpu_offload_gb,
            tiering_fs_dir=tiering_fs_dir,
            eviction_policy=offload_eviction_policy,
            store_threshold=offload_store_threshold,
            engine_id=engine_id,
        )
        extra_flags = list(extra)
        if not _has_cli_flag(extra_flags, "--enable-prefix-caching"):
            extra_flags.append("--enable-prefix-caching")
        extra_flags.extend(
            [
                "--kv-transfer-config",
                json.dumps(transfer_cfg),
            ]
        )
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
        if dry_run:
            print(
                json.dumps(
                    {
                        "profile": profile_name,
                        "tp_size": tp_size,
                        "env_overrides": added_env,
                        "kv_transfer_config": transfer_cfg,
                        "vllm_cmd": vllm_cmd,
                    },
                    indent=2,
                )
            )
            return

        _check_offload_shm_capacity(cpu_offload_gb)
        if tiering_fs_dir is not None:
            Path(tiering_fs_dir).mkdir(parents=True, exist_ok=True)

        vllm_proc: subprocess.Popen | None = None

        def _forward_offload_signal(signum, _frame):
            if vllm_proc is not None and vllm_proc.poll() is None:
                vllm_proc.send_signal(signum)

        prev_term = signal.signal(signal.SIGTERM, _forward_offload_signal)
        prev_int = signal.signal(signal.SIGINT, _forward_offload_signal)
        try:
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
            _cleanup_offload_shm(engine_id)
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
    lease_ttl_ms = getattr(args, "mooncake_lease_ttl_ms", mc.DEFAULT_KV_LEASE_TTL_MS)

    store_cfg = mc.local_dram_store(
        master_port,
        mooncake_dram_gb,
        local_buffer_size=buffer_size,
        protocol=protocol,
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
    if dry_run:
        print(
            json.dumps(
                {
                    "profile": profile_name,
                    "tp_size": tp_size,
                    "env_overrides": added_env,
                    "mooncake_store": store_cfg,
                    "vllm_cmd": vllm_cmd,
                },
                indent=2,
            )
        )
        return

    runtime_info = mc.check_mooncake_runtime(
        mooncake_dram_gb, tp_size, local_buffer_size=buffer_size
    )
    master_cmd = mc.master_command(
        master_port,
        metrics_port,
        default_kv_lease_ttl_ms=lease_ttl_ms,
        master_bin=runtime_info["master_bin"],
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


def _safe_git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ("git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _probe_mx_smi() -> dict[str, object]:
    """Return sanitized GPU count, availability, model, and driver version."""
    info: dict[str, object] = {
        "model": None,
        "count": 0,
        "available": 0,
        "driver": None,
    }
    if not shutil.which("mx-smi"):
        return info
    try:
        out = subprocess.check_output(
            ("mx-smi",),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return info

    models = re.findall(r"\|\s*\d+\s+(MetaX\s+[A-Za-z0-9_-]+)\s*\|", out)
    if models:
        info["model"] = models[0].strip()
        info["count"] = len(models)
    available = len(re.findall(r"\|\s*Available\s*\|", out))
    info["available"] = available

    driver_match = re.search(
        r"(?:Driver|MXC)\s+Version\s*[:|]?\s*([0-9]+(?:\.[0-9A-Za-z_-]+)+)",
        out,
        re.IGNORECASE,
    )
    if driver_match:
        info["driver"] = driver_match.group(1)
    else:
        try:
            ver_out = subprocess.check_output(
                ("mx-smi", "--show-version"),
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            m = re.search(
                r"(?:Driver|MXC)\s+Version\s*[:|]?\s*([0-9]+(?:\.[0-9A-Za-z_-]+)+)",
                ver_out,
                re.IGNORECASE,
            )
            if m:
                info["driver"] = m.group(1)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
    return info


def _probe_maca_version() -> str | None:
    maca_path = os.environ.get("MACA_PATH") or "/opt/maca"
    version_file = Path(maca_path) / "Version.txt"
    if version_file.is_file():
        try:
            for line in version_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if ":" in stripped:
                    stripped = stripped.split(":", 1)[1].strip()
                if stripped:
                    return stripped
        except OSError:
            pass
    if shutil.which("mxcc"):
        try:
            out = subprocess.check_output(
                ("mxcc", "--version"),
                text=True,
                stderr=subprocess.STDOUT,
                timeout=5,
            )
            m = re.search(r"(\d+\.\d+(?:\.\d+)+)", out)
            if m:
                return m.group(1)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
    return None


def _probe_nic_class(ib_root: Path = Path("/sys/class/infiniband")) -> str:
    """Classify host RDMA NIC without exposing device names, GUIDs, or IPs."""
    if not ib_root.is_dir():
        return "unknown" if sys.platform != "linux" else "none"
    try:
        entries = sorted(p for p in ib_root.iterdir() if p.is_dir())
    except OSError:
        return "unknown"
    if not entries:
        return "none"
    saw_roce = False
    for dev in entries:
        name = dev.name.lower()
        link_layer_file = dev / "ports" / "1" / "link_layer"
        link_layer = ""
        if link_layer_file.is_file():
            try:
                link_layer = link_layer_file.read_text(encoding="utf-8").strip().lower()
            except OSError:
                link_layer = ""
        if "mlx5" in name and link_layer != "ethernet":
            return "ib_mlx5"
        if "bnxt" in name or "roce" in name or link_layer == "ethernet":
            saw_roce = True
    return "roce" if saw_roce else "other_rdma"


def _probe_packages() -> dict[str, str | None]:
    pkgs: dict[str, str | None] = {}
    for pkg in ENV_FINGERPRINT_PACKAGES:
        try:
            pkgs[pkg] = importlib_metadata.version(pkg)
        except PackageNotFoundError:
            pkgs[pkg] = None
    return pkgs


def env_check() -> dict[str, object]:
    """Collect a sanitized hardware and software fingerprint safe for logs/PRs."""
    return {
        "git_sha": _safe_git_sha(),
        "python": (
            f"{sys.version_info.major}.{sys.version_info.minor}"
            f".{sys.version_info.micro}"
        ),
        "cpu_count": os.cpu_count(),
        "gpu": _probe_mx_smi(),
        "maca": _probe_maca_version(),
        "nic_class": _probe_nic_class(),
        "packages": _probe_packages(),
    }


def validate_sanitized_text(field_name: str, value: str) -> None:
    """Reject private IPs or local host paths before writing to tracked logs."""
    for label, pattern in PRIVATE_LEAK_PATTERNS:
        if pattern.search(value):
            raise ValueError(
                f"Field '{field_name}' contains a disallowed {label}; "
                "sanitize it before writing to the repository."
            )


def record_experiment(
    *,
    model: str,
    profile: str,
    topic: str,
    change: str,
    baseline: str,
    result: str,
    verdict: str,
    reason: str,
    accuracy: str = "n/a",
    mxkw_errors: int = 0,
    ref: str = "",
    date: str | None = None,
    git_sha: str | None = None,
    probe_env: bool = True,
    env_override: dict[str, object] | None = None,
    output_path: Path = EXPERIMENT_LOG,
) -> dict[str, object]:
    """Validate and append a sanitized experiment record to JSONL."""
    if verdict not in EXPERIMENT_VERDICTS:
        raise ValueError(
            f"Unsupported verdict {verdict!r}; expected one of {EXPERIMENT_VERDICTS}."
        )
    if mxkw_errors < 0:
        raise ValueError("--mxkw-errors must be non-negative.")

    text_fields = {
        "model": model,
        "profile": profile,
        "topic": topic,
        "change": change,
        "baseline": baseline,
        "result": result,
        "accuracy": accuracy,
        "reason": reason,
        "ref": ref,
    }
    for name, val in text_fields.items():
        validate_sanitized_text(name, val)

    if env_override is not None:
        env_summary = env_override
    elif probe_env:
        fp = env_check()
        gpu = fp["gpu"]
        assert isinstance(gpu, dict)
        pkgs = fp["packages"]
        assert isinstance(pkgs, dict)
        env_summary = {
            "gpu_model": gpu.get("model"),
            "gpu_count": gpu.get("count"),
            "driver": gpu.get("driver"),
            "maca": fp.get("maca"),
            "nic_class": fp.get("nic_class"),
            "torch": pkgs.get("torch"),
            "vllm": pkgs.get("vllm"),
        }
    else:
        env_summary = {}

    entry: dict[str, object] = {
        "date": date or time.strftime("%Y-%m-%d"),
        "git_sha": git_sha or _safe_git_sha(),
        "env": env_summary,
        "model": model,
        "profile": profile,
        "topic": topic,
        "change": change,
        "baseline": baseline,
        "result": result,
        "accuracy": accuracy,
        "mxkw_errors": mxkw_errors,
        "verdict": verdict,
        "reason": reason,
    }
    if ref:
        entry["ref"] = ref

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser(
        "plan", help="Show checked-out sources and wheel versions."
    )
    plan_parser.add_argument("--runtime", help="Runtime to select from the lock.")
    build_parser = sub.add_parser(
        "build",
        help="Build vllm, vllm-metax, and kernvane-kernels wheels from tracked sources.",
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
    env_check_parser = sub.add_parser(
        "env-check",
        help="Print a sanitized hardware and software fingerprint for benchmarks/PRs.",
    )
    env_check_parser.add_argument(
        "--compact",
        action="store_true",
        help="Print single-line JSON instead of indented JSON.",
    )
    record_parser = sub.add_parser(
        "record-exp",
        help="Append a sanitized A/B experiment record to docs/developing/experiments.jsonl.",
    )
    record_parser.add_argument("--model", required=True, help="Public model name.")
    record_parser.add_argument(
        "--profile",
        default="custom",
        help="Serve profile name or workload tag (e.g. sage21-agent-tp8, microbench).",
    )
    record_parser.add_argument(
        "--topic",
        required=True,
        help="Short area tag (e.g. mla, moe, kda, eplb, comm, cudagraph, scheduling).",
    )
    record_parser.add_argument(
        "--change",
        required=True,
        help="Concise description of the change or knob diff.",
    )
    record_parser.add_argument(
        "--baseline", required=True, help="Baseline measurement summary."
    )
    record_parser.add_argument(
        "--result", required=True, help="After-change measurement summary."
    )
    record_parser.add_argument(
        "--verdict",
        choices=EXPERIMENT_VERDICTS,
        required=True,
        help="Outcome classification.",
    )
    record_parser.add_argument(
        "--reason", required=True, help="One-sentence engineering takeaway."
    )
    record_parser.add_argument(
        "--accuracy",
        default="n/a",
        help="Accuracy check result (e.g. 'pass (Math+16K NIAH)').",
    )
    record_parser.add_argument(
        "--mxkw-errors",
        type=int,
        default=0,
        help="Count of MXKW driver warnings/errors observed during the run.",
    )
    record_parser.add_argument(
        "--ref", default="", help="Optional PR or commit reference (e.g. 'PR #70')."
    )
    record_parser.add_argument(
        "--date", default=None, help="Override date (YYYY-MM-DD)."
    )
    record_parser.add_argument(
        "--git-sha", default=None, help="Override 12-char git SHA."
    )
    record_parser.add_argument(
        "--no-env-probe",
        action="store_true",
        help="Skip live hardware probing (useful when logging offline).",
    )
    record_parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT_LOG,
        help="Destination JSONL file (default: docs/developing/experiments.jsonl).",
    )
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
        "--profile",
        choices=tuple(sorted(SERVE_PROFILES)),
        default=None,
        help=(
            "Apply a validated serving preset (explicit flags after '--' "
            "override preset defaults)."
        ),
    )
    serve_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved serving command and env overrides without launching.",
    )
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
    serve_parser.add_argument(
        "--mooncake-lease-ttl-ms",
        type=int,
        default=60000,
        help="KV object lease TTL in ms for managed mooncake_master (default: 60000).",
    )
    serve_parser.add_argument(
        "--cpu-offload-gb",
        type=int,
        default=None,
        help=(
            "Enable native vLLM OffloadingConnector with this many total GiB of "
            "host pinned RAM in /dev/shm (zero external daemon; mutually exclusive "
            "with --mooncake-dram-gb)."
        ),
    )
    serve_parser.add_argument(
        "--tiering-fs-dir",
        type=Path,
        default=None,
        help=(
            "Optional L3 local/shared filesystem directory for TieringOffloadingSpec "
            "(requires --cpu-offload-gb)."
        ),
    )
    serve_parser.add_argument(
        "--offload-eviction-policy",
        choices=("lru", "arc"),
        default="lru",
        help="Eviction policy for native --cpu-offload-gb (default: lru).",
    )
    serve_parser.add_argument(
        "--offload-store-threshold",
        type=int,
        default=0,
        help=(
            "Reuse threshold for CPUOffloadingSpec (>=2 filters one-shot prompts; "
            "not supported with --tiering-fs-dir)."
        ),
    )
    serve_parser.add_argument(
        "--kv-policy",
        choices=KV_POLICIES,
        default="off",
        help=(
            "Automatic KV/state layout policy via kernvane-kernels state_tuner "
            "(off, auto, strict, lossless, max-cap; default: off)."
        ),
    )
    serve_parser.add_argument(
        "--kv-workload",
        type=Path,
        help="Use the workload envelope from a tune-state report; TP must match",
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
        elif args.command == "env-check":
            indent = None if args.compact else 2
            print(json.dumps(env_check(), indent=indent))
        elif args.command == "record-exp":
            entry = record_experiment(
                model=args.model,
                profile=args.profile,
                topic=args.topic,
                change=args.change,
                baseline=args.baseline,
                result=args.result,
                verdict=args.verdict,
                reason=args.reason,
                accuracy=args.accuracy,
                mxkw_errors=args.mxkw_errors,
                ref=args.ref,
                date=args.date,
                git_sha=args.git_sha,
                probe_env=not args.no_env_probe,
                output_path=args.output,
            )
            print(json.dumps(entry, ensure_ascii=False))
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
