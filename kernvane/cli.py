# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unified top-level CLI entrypoint for Kernvane.

Subcommands:
- ``kernvane serve ...``: launch OpenAI-compatible inference server
- ``kernvane build-ops [--all|--decode|--moe-kda] [--install]``: compile C550 ops
- ``kernvane collect-env``: print runtime / hardware / MACA environment diagnostics
- ``kernvane precision-manifest``: print active precision fast-path manifest
"""

from __future__ import annotations

import argparse
import os
import sys


def _cmd_serve(argv: list[str]) -> int:
    os.execve(
        sys.executable,
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server", *argv],
        os.environ.copy(),
    )
    return 0


def _cmd_build_ops(argv: list[str]) -> int:
    from kernvane.ops._build import main as build_ops_main

    saved = sys.argv
    try:
        sys.argv = ["kernvane build-ops", *argv]
        build_ops_main()
    finally:
        sys.argv = saved
    return 0


def _cmd_collect_env() -> int:
    from kernvane import collect_env

    collect_env()
    return 0


def _cmd_precision_manifest() -> int:
    from kernvane.diagnostics.precision_registry import format_precision_manifest

    print(format_precision_manifest())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kernvane",
        description="Kernvane inference engine CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "serve",
        help="Launch the OpenAI-compatible inference server (forwards all extra flags).",
        add_help=False,
    )
    sub.add_parser(
        "build-ops",
        help="Build native C550 operator libraries with SHA-256 sidecars.",
        add_help=False,
    )
    sub.add_parser(
        "collect-env",
        help="Print Kernvane / MACA / PyTorch environment diagnostics.",
    )
    sub.add_parser(
        "precision-manifest",
        help="Print the active Kernvane precision fast-path manifest.",
    )

    args, remainder = parser.parse_known_args(argv)
    if args.command == "serve":
        return _cmd_serve(remainder)
    if args.command == "build-ops":
        return _cmd_build_ops(remainder)
    if args.command == "collect-env":
        return _cmd_collect_env()
    if args.command == "precision-manifest":
        return _cmd_precision_manifest()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
