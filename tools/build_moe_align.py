# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Build the optional align-only extension outside the serving process."""

import argparse
import shutil
import tempfile
from pathlib import Path

from torch.utils.cpp_extension import load


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install", action="store_true", help="Install into this checkout"
    )
    args = parser.parse_args()
    plugin = Path(__file__).resolve().parents[1] / "vllm_metax"
    source = plugin / "models/glm5next/metax/csrc/sage21_decode_ops.cu"
    ext = load(
        name="_moe_align",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-DKERNVANE_MOE_ALIGN_ONLY"],
        verbose=True,
    )
    if not ext.checked_moe_align or not callable(ext.fast_moe_align_block_size):
        raise RuntimeError("Missing checked alignment binding")
    if not args.install:
        print(ext.__file__)
        return

    target = plugin / "ops/_moe_align.so"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        shutil.copy2(ext.__file__, staged)
        staged.replace(target)
    print(target)


if __name__ == "__main__":
    main()
