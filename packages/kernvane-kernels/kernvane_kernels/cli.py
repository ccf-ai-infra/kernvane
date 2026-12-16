# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CLI for prebuilding and verifying kernvane-kernels shared libraries."""

from __future__ import annotations

import argparse

from kernvane_kernels.ops import int8_paged_mqa


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="kernvane-kernels",
        description="Build and inspect standalone MetaX native GPU kernels.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser(
        "build", help="Prebuild native .so libraries with SHA-256 sidecars"
    )
    b.add_argument("--all", action="store_true", help="Build all registered kernels")
    b.add_argument(
        "--install", action="store_true", help="Install .so next to Python ops"
    )
    args = parser.parse_args()

    if args.cmd == "build" and args.all:
        dest = int8_paged_mqa.LIBRARY.prebuilt_path if args.install else None
        out = int8_paged_mqa.LIBRARY.build(dest)
        print(f"Built {int8_paged_mqa.OP_NAME}: {out}")


if __name__ == "__main__":
    main()
