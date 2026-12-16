# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Offline bijection, 32-bank LDS conflict, and C++17 parity tests for layout.cuh."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest

from kernvane_kernels.runtime.jit import collect_local_sources, compute_source_hash

_PKG_ROOT = Path(__file__).resolve().parents[1]
_COMMON_INC = _PKG_ROOT / "csrc" / "common"
_LAYOUT_CUH = _COMMON_INC / "layout.cuh"
_PAGED_MQA_CU = _PKG_ROOT / "csrc" / "attention" / "int8_paged_mqa.cu"


def _swizzle(off: int, b_bits: int, m_bits: int, s_bits: int) -> int:
    if b_bits == 0:
        return off
    mask = ((1 << b_bits) - 1) << (m_bits + s_bits)
    return off ^ ((off & mask) >> s_bits)


def _max_bank_ways(byte_addrs_per_lane: list[list[int]], group_size: int) -> int:
    """Exact 32-bank (4B/bank) LDS conflict count, ignoring same-word broadcasts."""
    worst = 1
    for start in range(0, len(byte_addrs_per_lane), group_size):
        bank_to_words: dict[int, set[int]] = {}
        for lane_addrs in byte_addrs_per_lane[start : start + group_size]:
            for baddr in lane_addrs:
                word = baddr >> 2
                bank = word & 31
                bank_to_words.setdefault(bank, set()).add(word)
        ways = max((len(words) for words in bank_to_words.values()), default=1)
        worst = max(worst, ways)
    return worst


def test_swizzle_presets_are_bijective_and_in_bounds() -> None:
    cases = [
        # (rows, cols, elem_bytes, B, M, S)
        (16, 32, 4, 4, 1, 4),  # Swizzle128B_I32_Wave64 KTile
        (320, 32, 4, 4, 1, 4),  # Swizzle128B_I32_Wave64 QTile (H=64, MAX_GRP_N=5)
        (16, 64, 2, 4, 2, 4),  # Swizzle128B_BF16_8B
        (16, 128, 1, 3, 4, 3),  # Swizzle128B_16B_Byte
    ]
    for rows, cols, _eb, b_bits, m_bits, s_bits in cases:
        seen: set[int] = set()
        for r in range(rows):
            for c in range(cols):
                off = _swizzle(r * cols + c, b_bits, m_bits, s_bits)
                assert 0 <= off < rows * cols
                # Self-inverse (involution) property
                assert _swizzle(off, b_bits, m_bits, s_bits) == r * cols + c
                seen.add(off)
        assert len(seen) == rows * cols


def test_int8_paged_mqa_swizzle_achieves_zero_bank_conflicts() -> None:
    """Verify Swizzle128B_I32_Wave64 eliminates conflicts on QTile & KTile."""

    def naive_baddr(r: int, c: int) -> int:
        return (r * 32 + c) * 4

    def swiz_baddr(r: int, c: int) -> int:
        return _swizzle(r * 32 + c, 4, 1, 4) * 4

    def swiz_16b_baddr(r: int, c: int) -> int:
        return _swizzle(r * 32 + c, 3, 2, 3) * 4

    # Negative controls: naive has 16-way conflict; 3-bit NVIDIA 16B swizzle has 2-way
    naive_rd = _max_bank_ways(
        [[naive_baddr(lane & 15, lane >> 4)] for lane in range(64)], 16
    )
    assert naive_rd == 16
    nv_swiz_rd = _max_bank_ways(
        [[swiz_16b_baddr(lane & 15, lane >> 4)] for lane in range(64)], 16
    )
    assert nv_swiz_rd == 2

    # KTile & QTile MMA reads: strict 1-way on BOTH 16-lane and 32-lane groups
    for base_row in (0, 16, 32, 48, 256):
        for k in range(8):
            lanes = [
                [swiz_baddr(base_row + (lane & 15), k * 4 + (lane >> 4))]
                for lane in range(64)
            ]
            assert _max_bank_ways(lanes, 16) == 1
            assert _max_bank_ways(lanes, 32) == 1

    # KTile 64-bit uint2 writes (lane -> row=lane>>2, col=(lane&3)*8 + 2*i)
    for vec_i in range(4):
        lanes = [
            [
                swiz_baddr(lane >> 2, (lane & 3) * 8 + vec_i * 2),
                swiz_baddr(lane >> 2, (lane & 3) * 8 + vec_i * 2 + 1),
            ]
            for lane in range(64)
        ]
        # Each uint2 store must land on 2 consecutive 4B words
        for pair in lanes:
            assert pair[1] == pair[0] + 4
        assert _max_bank_ways(lanes, 16) == 1

    # QTile 64-bit uint2 writes (tid -> qrow=tid>>3, qcol=(tid&7)*4 + {0,2})
    for half in (0, 2):
        lanes = [
            [
                swiz_baddr(tid >> 3, (tid & 7) * 4 + half),
                swiz_baddr(tid >> 3, (tid & 7) * 4 + half + 1),
            ]
            for tid in range(64)
        ]
        for pair in lanes:
            assert pair[1] == pair[0] + 4
        assert _max_bank_ways(lanes, 16) == 1


def test_wave64_bf16_and_i8_k32_mma_swizzle_zero_conflicts() -> None:
    """Verify Swizzle128B_BF16_8B (16x16x16 BF16) and 16x16x32 INT8 MMA reads."""

    def bf16_baddr(r: int, c: int) -> int:
        return _swizzle(r * 64 + c, 4, 2, 4) * 2

    # BF16 16x16x16 MMA: each lane reads 4 bf16 (8B = two 4B words) at (r, kt*16 + g*4)
    for k_tile in range(4):
        lanes = [
            [
                bf16_baddr(lane & 15, k_tile * 16 + (lane >> 4) * 4),
                bf16_baddr(lane & 15, k_tile * 16 + (lane >> 4) * 4 + 2),
            ]
            for lane in range(64)
        ]
        for pair in lanes:
            assert pair[1] == pair[0] + 4
        assert _max_bank_ways(lanes, 16) == 1

    # INT8 16x16x32 MMA: each lane reads 2 int32 (8B = uint2) at (r, kt*8 + g*2)
    def i32_baddr(r: int, c: int) -> int:
        return _swizzle(r * 32 + c, 4, 1, 4) * 4

    for k_tile in range(4):
        lanes = [
            [
                i32_baddr(lane & 15, k_tile * 8 + (lane >> 4) * 2),
                i32_baddr(lane & 15, k_tile * 8 + (lane >> 4) * 2 + 1),
            ]
            for lane in range(64)
        ]
        for pair in lanes:
            assert pair[1] == pair[0] + 4
        assert _max_bank_ways(lanes, 16) == 1


def test_int8_paged_mqa_jit_hash_tracks_common_headers() -> None:
    sources = collect_local_sources(_PAGED_MQA_CU, (_COMMON_INC,))
    names = {p.name for p in sources}
    assert "int8_paged_mqa.cu" in names
    assert "arch.cuh" in names
    assert "layout.cuh" in names
    h = compute_source_hash(_PAGED_MQA_CU, (_COMMON_INC,))
    assert len(h) == 16


def test_cpp17_header_compiles_and_matches_python_reference() -> None:
    """Compile layout.cuh with a host C++17 compiler and verify exact parity."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No host C++17 compiler available")

    driver_src = r"""
#include <cassert>
#include <cstdint>
#include <iostream>
#include "layout.cuh"

using namespace kernvane_kernels;

struct U2 { uint32_t x; uint32_t y; };

int main() {
  // 1. PaddedStride checks
  static_assert(PaddedStride<4, 32, 4>::VALUE == 33, "stride33");
  static_assert(PaddedStride<2, 128, 16>::VALUE == 136, "stride136");
  static_assert(PaddedStride<1, 512, 8>::VALUE == 520, "stride520");

  // 2. QTile / KTile storage & swizzle round-trip via load_vec/store_vec
  using KTile = LdsTile<int32_t, 16, 32, Swizzle128B_I32_Wave64>;
  using QTile = LdsTile<int32_t, 320, 32, Swizzle128B_I32_Wave64>;
  static_assert(KTile::STORAGE_BYTES == 2048, "KTile zero padding");
  static_assert(QTile::STORAGE_BYTES == 40960, "QTile zero padding");

  alignas(16) int32_t buf[KTile::STORAGE_ELEMS] = {};
  KTile tile(buf);
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 32; c += 2) {
      U2 v{static_cast<uint32_t>(r * 100 + c),
           static_cast<uint32_t>(r * 100 + c + 1)};
      tile.store_vec<U2>(r, c, v);
    }
  }
  using Mma = MmaAtom_Wave64_16x16x16_I8;
  for (int lane = 0; lane < 64; ++lane) {
    for (int k = 0; k < 8; ++k) {
      auto ac = Mma::a_coord_i32(lane, k);
      int32_t got = tile(ac);
      int32_t expected = (lane & 15) * 100 + (k * 4 + (lane >> 4));
      assert(got == expected);
    }
    for (int e = 0; e < 4; ++e) {
      auto cc = Mma::c_coord(lane, e);
      assert(cc.row == (lane >> 4) * 4 + e);
      assert(cc.col == (lane & 15));
    }
  }

  // 3. Print sample offsets for cross-check against Python
  std::cout << KTile::elem_offset(0, 0) << ","
            << KTile::elem_offset(5, 13) << ","
            << KTile::elem_offset(15, 31) << ","
            << QTile::elem_offset(319, 30) << ","
            << LdsTile<uint16_t, 16, 64, Swizzle128B_BF16_8B>::elem_offset(11, 28)
            << "\n";
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "verify_layout.cpp"
        bin_path = Path(tmpdir) / "verify_layout"
        src_path.write_text(driver_src, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_COMMON_INC}",
                str(src_path),
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        out = subprocess.check_output([str(bin_path)], text=True).strip()

    expected = ",".join(
        str(v)
        for v in (
            _swizzle(0 * 32 + 0, 4, 1, 4),
            _swizzle(5 * 32 + 13, 4, 1, 4),
            _swizzle(15 * 32 + 31, 4, 1, 4),
            _swizzle(319 * 32 + 30, 4, 1, 4),
            _swizzle(11 * 64 + 28, 4, 2, 4),
        )
    )
    assert out == expected
