# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Offline CPU verifier for Layer-0 Wave64 MMA atoms and PaddedTile LDS layout."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from kernvane_kernels.runtime.arch import get_arch_info
from kernvane_kernels.runtime.jit import find_mxcc, resolve_csrc_root

WAVE_SIZE = 64
LDS_NUM_BANKS = 32
LDS_BANK_WIDTH_BYTES = 4
METAX_LDS_GROUP_LANES = 16


def default_lds_pad_elems(elem_bytes: int, cols: int, vec_bytes: int = 4) -> int:
    """Python mirror of ``default_lds_pad_elems<T, Cols, VecBytes>()`` in mma_atom.cuh."""
    assert cols > 0
    assert vec_bytes in (4, 8, 16)
    assert vec_bytes % elem_bytes == 0
    elem_align = vec_bytes // elem_bytes
    aligned_cols = ((cols + elem_align - 1) // elem_align) * elem_align
    row_bytes = aligned_cols * elem_bytes
    vec_banks = vec_bytes // LDS_BANK_WIDTH_BYTES
    bank_step = (row_bytes // LDS_BANK_WIDTH_BYTES) & 31
    optimal = ((bank_step // vec_banks) & 1) == 1
    return (
        (aligned_cols - cols) if optimal else (aligned_cols + elem_align - cols)
    )


def simulate_lds_bank_ways(
    row_bytes: int,
    access_byte_offsets: list[int],
    access_bytes: int,
    *,
    group_lanes: int = METAX_LDS_GROUP_LANES,
) -> int:
    """Compute max bank conflict way count across MetaX 16-lane LDS transactions."""
    max_ways = 1
    words_per_access = max(1, access_bytes // LDS_BANK_WIDTH_BYTES)
    for base in range(0, len(access_byte_offsets), group_lanes):
        group = access_byte_offsets[base : base + group_lanes]
        # Each 4-byte word in a vector transaction hits a bank; track unique
        # 4-byte word addresses so broadcast hits to the same address don't count.
        bank_to_words: dict[int, set[int]] = {}
        for off in group:
            assert off % min(access_bytes, 16) == 0, f"misaligned LDS offset {off}"
            for w in range(words_per_access):
                word_addr = (off // LDS_BANK_WIDTH_BYTES) + w
                bank = word_addr % LDS_NUM_BANKS
                bank_to_words.setdefault(bank, set()).add(word_addr)
        if bank_to_words:
            max_ways = max(max_ways, max(len(v) for v in bank_to_words.values()))
    return max_ways


@pytest.mark.parametrize(
    ("name", "m", "n", "k", "k_per_lane"),
    [
        ("MmaAtom_Wave64_16x16x16_BF16", 16, 16, 16, 4),
        ("MmaAtom_Wave64_16x16x16_I8", 16, 16, 16, 4),
        ("MmaAtom_Wave64_16x16x32_I8", 16, 16, 32, 8),
    ],
)
def test_mma_atom_lane_mapping_bijective(
    name: str, m: int, n: int, k: int, k_per_lane: int
) -> None:
    """Every A[M,K], B[N,K], and C[M,N] coordinate must be covered exactly once."""
    a_coords: list[tuple[int, int]] = []
    b_coords: list[tuple[int, int]] = []
    c_coords: list[tuple[int, int]] = []

    for lane in range(WAVE_SIZE):
        ar = lane & 15
        ak0 = (lane >> 4) * k_per_lane
        bc = lane & 15
        bk0 = (lane >> 4) * k_per_lane
        for dk in range(k_per_lane):
            a_coords.append((ar, ak0 + dk))
            b_coords.append((bc, bk0 + dk))
        for i in range(4):
            c_coords.append(((lane >> 4) * 4 + i, lane & 15))

    assert len(a_coords) == m * k
    assert len(set(a_coords)) == m * k, f"{name}: overlapping A coordinates"
    assert all(0 <= r < m and 0 <= c < k for r, c in a_coords)

    assert len(b_coords) == n * k
    assert len(set(b_coords)) == n * k, f"{name}: overlapping B coordinates"
    assert all(0 <= r < n and 0 <= c < k for r, c in b_coords)

    assert len(c_coords) == m * n
    assert len(set(c_coords)) == m * n, f"{name}: overlapping C coordinates"
    assert all(0 <= r < m and 0 <= c < n for r, c in c_coords)


def test_mma_16x16x32_i8_k_split_lowering_exact() -> None:
    """Verify the C550 2x(16x16x16_i8) K-split lowering computes exact INT8 GEMM."""
    g = torch.Generator().manual_seed(42)
    a = torch.randint(-12, 12, (16, 32), dtype=torch.int32, generator=g)
    b = torch.randint(-12, 12, (16, 32), dtype=torch.int32, generator=g)
    ref = a @ b.t()

    # Simulate C550 two-call K-split: Call 1 = even 4-byte K chunks, Call 2 = odd.
    even_k = [k for g_idx in range(4) for k in range(g_idx * 8, g_idx * 8 + 4)]
    odd_k = [k for g_idx in range(4) for k in range(g_idx * 8 + 4, g_idx * 8 + 8)]
    assert sorted(even_k + odd_k) == list(range(32))
    out = (a[:, even_k] @ b[:, even_k].t()) + (a[:, odd_k] @ b[:, odd_k].t())
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    ("elem_bytes", "cols", "vec_bytes", "expected_max_ways"),
    [
        # int32 x 32 -> stride 33 (132B): strict 1-way
        (4, 32, 4, 1),
        # fp32 x 128 -> stride 129 (516B): strict 1-way
        (4, 128, 4, 1),
        # int8 x 128 -> stride 132 (132B): strict 1-way
        (1, 128, 4, 1),
        # bf16 x 32/64/128 with 8B (bf16x4 / uint2) loads: strict 1-way
        (2, 32, 8, 1),
        (2, 64, 8, 1),
        (2, 128, 8, 1),
        # bf16 x 64/128 with 16B (uint4) loads: theoretical optimum 2-way
        (2, 64, 16, 2),
        (2, 128, 16, 2),
    ],
)
def test_padded_tile_conflict_free_16lane_column_reads(
    elem_bytes: int, cols: int, vec_bytes: int, expected_max_ways: int
) -> None:
    """Verify PaddedTile achieves optimal bank conflict count on 16-lane column reads."""
    pad = default_lds_pad_elems(elem_bytes, cols, vec_bytes)
    stride = cols + pad
    row_bytes = stride * elem_bytes
    assert row_bytes % vec_bytes == 0

    # Simulate 16 lanes reading column 0 across rows 0..15 (worst-case strided MMA read).
    offsets_padded = [r * row_bytes for r in range(16)]
    ways_padded = simulate_lds_bank_ways(row_bytes, offsets_padded, vec_bytes)
    assert ways_padded <= expected_max_ways, (
        f"stride={stride} ({row_bytes}B) got {ways_padded}-way > {expected_max_ways}-way"
    )

    # Confirm unpadded power-of-2 rows of >=128B would suffer severe 16-way conflicts.
    unpadded_row_bytes = cols * elem_bytes
    if unpadded_row_bytes % 128 == 0:
        offsets_raw = [r * unpadded_row_bytes for r in range(16)]
        ways_raw = simulate_lds_bank_ways(unpadded_row_bytes, offsets_raw, vec_bytes)
        assert ways_raw == 16
        assert ways_padded < ways_raw


def test_mma_atom_header_present_and_bounded() -> None:
    hdr = resolve_csrc_root() / "common" / "mma_atom.cuh"
    assert hdr.is_file()
    lines = hdr.read_text(encoding="utf-8").splitlines()
    # Enforce the Issue #52 slim Layer-0 budget (~200 lines, no heavy template bloat).
    assert len(lines) <= 240, f"mma_atom.cuh grew too large ({len(lines)} lines)"
    text = "\n".join(lines)
    for symbol in (
        "MmaAtom_Wave64_16x16x16_BF16",
        "MmaAtom_Wave64_16x16x16_I8",
        "MmaAtom_Wave64_16x16x32_I8",
        "default_lds_pad_elems",
        "PaddedTile",
    ):
        assert symbol in text


@pytest.mark.skipif(
    not torch.cuda.is_available() or find_mxcc() is None,
    reason="Requires MetaX GPU and mxcc",
)
def test_mma_atom_and_padded_tile_c550_gpu_exact() -> None:
    """Compile and execute mma_atom.cuh + PaddedTile on real MetaX C550 hardware."""
    arch = get_arch_info()
    if not arch.is_xcore1000:
        pytest.skip(f"C550 xcore1000 only (got {arch.family})")

    mxcc = find_mxcc()
    assert mxcc is not None
    inc_dir = resolve_csrc_root() / "common"

    cu_src = r"""
#include "mma_atom.cuh"

using namespace kernvane_kernels;

__global__ void test_mma_i8_k32_kernel(const int8_t* __restrict__ A,
                                       const int8_t* __restrict__ B,
                                       int32_t* __restrict__ C) {
  __shared__ int8_t smem_a[PaddedTile<int8_t, 16, 32, default_lds_pad_elems<int8_t, 32, 8>()>::kTotalElems];
  __shared__ int8_t smem_b[PaddedTile<int8_t, 16, 32, default_lds_pad_elems<int8_t, 32, 8>()>::kTotalElems];
  PaddedTile<int8_t, 16, 32, default_lds_pad_elems<int8_t, 32, 8>()> tile_a(smem_a);
  PaddedTile<int8_t, 16, 32, default_lds_pad_elems<int8_t, 32, 8>()> tile_b(smem_b);

  const int lane = threadIdx.x;
  using Atom = MmaAtom_Wave64_16x16x32_I8;
  const int r = Atom::a_row(lane);
  const int k0 = Atom::a_k_base(lane);

  int2 va = *reinterpret_cast<const int2*>(A + r * 32 + k0);
  int2 vb = *reinterpret_cast<const int2*>(B + r * 32 + k0);
  tile_a.store_vec<int2>(r, k0, va);
  tile_b.store_vec<int2>(r, k0, vb);
  __syncthreads();

  int2 la = tile_a.load_vec<int2>(r, k0);
  int2 lb = tile_b.load_vec<int2>(r, k0);
  i32x4 acc = {0, 0, 0, 0};
  acc = Atom::mma(la, lb, acc);

  const int cc = Atom::c_col(lane);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    C[Atom::c_row(lane, i) * 16 + cc] = acc[i];
  }
}

extern "C" int launch_test_mma_i8_k32(const void* a, const void* b, void* c, void* stream) {
  test_mma_i8_k32_kernel<<<1, 64, 0, reinterpret_cast<mcStream_t>(stream)>>>(
      reinterpret_cast<const int8_t*>(a),
      reinterpret_cast<const int8_t*>(b),
      reinterpret_cast<int32_t*>(c));
  return static_cast<int>(mcGetLastError());
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cu_path = Path(tmp) / "test_mma_atom.cu"
        so_path = Path(tmp) / "test_mma_atom.so"
        cu_path.write_text(cu_src, encoding="utf-8")
        subprocess.run(
            [
                mxcc,
                "-x",
                "maca",
                "-O3",
                "-std=c++17",
                "--shared",
                "-fPIC",
                "-I",
                str(inc_dir),
                str(cu_path),
                "-o",
                str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.launch_test_mma_i8_k32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.launch_test_mma_i8_k32.restype = ctypes.c_int

        a = torch.randint(-10, 10, (16, 32), dtype=torch.int8, device="cuda")
        b = torch.randint(-10, 10, (16, 32), dtype=torch.int8, device="cuda")
        c = torch.zeros((16, 16), dtype=torch.int32, device="cuda")
        rc = lib.launch_test_mma_i8_k32(
            a.data_ptr(),
            b.data_ptr(),
            c.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0
        torch.cuda.synchronize()
        ref = a.cpu().to(torch.int32) @ b.cpu().to(torch.int32).t()
        assert torch.equal(c.cpu(), ref)
