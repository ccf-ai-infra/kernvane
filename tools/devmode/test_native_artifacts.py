# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Controller invariants for the L3 probe, without Torch or MACA."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import native_artifacts as n


class TestNative(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "native_rms.cu"
        self.template = n.SOURCE.read_text()
        self.src.write_text(self.template)
        self.digest = n.sha(self.src.read_bytes())
        p = patch.object(n, "SOURCE", self.src)
        p.start()
        self.addCleanup(p.stop)
        self.spec = dict(target=n.TARGET, eps=1e-6)

    def test_distinct_variants(self):
        keys = {n.sha(n.variant(self.template, i).encode()) for i in range(1, 21)}
        self.assertEqual(len(keys), 20)
        self.assertEqual(len({n.revision(k) for k in keys}), 20)
        with self.assertRaises(ValueError):
            n.variant(self.template, 21)

    def test_pin_and_target(self):
        with self.assertRaises(ValueError):
            n.NativeCompiler(dict(target=["other", 80, 64]))
        self.src.write_text("changed")
        with self.assertRaises(ValueError):
            n.read_pinned(self.src, self.digest)
        link = self.src.with_suffix(".link")
        link.symlink_to(self.src)
        with self.assertRaises(ValueError):
            n.read_pinned(link, n.sha(link.read_bytes()))

    def test_failed_build_never_published(self):
        cc = n.NativeCompiler(self.spec)
        with patch.object(cc, "invoke", side_effect=ValueError("build")):
            with self.assertRaises(ValueError):
                cc.prepare(self.digest)
        self.assertFalse(cc.cache)
        self.assertFalse(list(cc.root.glob("*.so")))

    def test_private_cache_bound_and_reuse(self):
        cc = n.NativeCompiler(self.spec, limit=1)
        with self.assertRaises(FileExistsError):
            n.NativeCompiler(self.spec)

        def fake(*args):
            self.assertIn("-include-device-pch", args)
            self.assertIn("-include-host-pch", args)
            (cc.root / "pending.so").write_bytes(b"first")

        with patch.object(cc, "invoke", side_effect=fake) as invoke:
            first = cc.prepare(self.digest)
            self.assertFalse(first["reuse"])
            self.assertEqual(first["ticket"]["binary"], n.sha(b"first"))
            self.assertTrue(cc.prepare(self.digest)["reuse"])
            self.src.write_text("changed")
            with self.assertRaises(ValueError):
                cc.prepare(self.digest)
            with self.assertRaisesRegex(ValueError, "budget"):
                cc.prepare(n.sha(self.src.read_bytes()))
            invoke.assert_called_once()
        self.assertEqual((cc.root / (self.digest + ".so")).read_bytes(), b"first")


class ComputeSites(unittest.TestCase):
    def test_compute_only(self):
        n.validate_sites(("rms",), False, False)
        n.validate_sites(("gemm", "attn"), True, True)
        n.validate_sites(("moe_sum",), True, True)
        for bad in ("allreduce", "all_reduce", "moe", "../gemm"):
            with self.assertRaises(ValueError):
                n.source_for(bad)
            with self.assertRaises(ValueError):
                n.validate_sites((bad,), True, True)
        for sites in ((), ("moe_sum", "attn"), ("gemm", "gemm"), ("rms", "attn")):
            with self.assertRaises(ValueError):
                n.validate_sites(sites, True, True)
        for native, retained in ((True, False), (False, True), (False, False)):
            with self.assertRaises(ValueError):
                n.validate_sites(("attn",), native, retained)

    def test_unique_sources_per_abi(self):
        keys = set()
        for site in n.EXTRA_SITES:
            src = n.source_for(site)
            self.assertEqual(src.name, "native_" + site + ".cu")
            template = src.read_text()
            self.assertIn(f"int kv_{site}_v1(", template)
            keys.update(n.sha(n.variant(template, i).encode()) for i in range(1, 21))
        self.assertEqual(len(keys), 60)
        self.assertEqual(len({n.revision(k) for k in keys}), 60)

    def test_cross_site_reuse_denied(self):
        with (
            TemporaryDirectory() as d,
            patch.object(n, "SOURCE", Path(d) / "native_rms.cu"),
        ):
            cc = n.NativeCompiler(dict(target=n.TARGET, eps=1e-6))
            for site in ("attn", "gemm"):
                n.source_for(site).write_bytes(b"same")

            def fake(*args):
                (cc.root / "pending.so").write_bytes(b"fake-lib")

            digest = n.sha(b"same")
            with patch.object(cc, "invoke", side_effect=fake):
                cc.prepare(digest, "attn")
                with self.assertRaisesRegex(ValueError, "site mismatch"):
                    cc.prepare(digest, "gemm")
