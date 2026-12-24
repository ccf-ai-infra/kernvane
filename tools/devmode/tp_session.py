# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Two-phase commit, same full audit and short workload on each rank."""

import json
import hashlib
from pathlib import Path
import time
import os
import argparse
import regex as re

from bench import BATCHES, fixed_prompts, run_batch, same_model, engine_options

from resident_rss import snap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("tp", type=int, choices=(4, 8))
    parser.add_argument(
        "--native",
        action="store_true",
        required=True,
        help="C550 native compute (offline L3)",
    )
    parser.add_argument(
        "--retain-stock",
        required=True,
        action="store_true",
        help="restore original native-probe decode graphs without recapture",
    )
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run the veto and two trials per site, not a timing study",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="read local operator source digests instead of synthetic changes",
    )
    from native_artifacts import EXTRA_SITES, validate_sites

    parser.add_argument(
        "--sites", nargs="+", choices=("rms", *EXTRA_SITES), default=["rms"]
    )
    parser.add_argument(
        "--allow-rounded",
        action="store_true",
        help="report BF16 candidate deltas; rollback remains exact",
    )
    args = parser.parse_args()
    try:
        validate_sites(args.sites, args.native, args.retain_stock)
    except ValueError as exc:
        parser.error(str(exc))
    if args.stdin and args.smoke:
        parser.error("--stdin cannot be combined with --smoke")
    if args.stdin and len(args.sites) != 1:
        parser.error("--stdin requires one site")
    if args.allow_rounded and "rms" in args.sites:
        parser.error("RMS requires exact results")
    tag, tp = args.tag, args.tp
    if not re.fullmatch("[a-zA-Z0-9_-]{1,48}", tag) or not 0 <= args.repeat <= 500:
        parser.error("invalid tag or repeat budget")
    root = Path(os.environ["LAB"]).resolve()
    rounds = 2 if args.smoke else 20 + args.repeat
    (root / "results").mkdir(exist_ok=True)
    capacity, limit = 8, 64
    out = (root / "results" / (tag + ".jsonl")).open("x")
    t0 = time.monotonic()
    from native_artifacts import NativeCompiler, source_for, revision, variant as edit

    src = source_for(args.sites[0])
    template = src.read_text()
    if not args.stdin and src.parent != root / (tag + ".work"):
        raise ValueError("replay requires a private <LAB>/<tag>.work copy")

    def edits():
        if args.stdin:
            while True:
                try:
                    digest = input().strip()
                except EOFError:
                    return
                if digest == "stop":
                    return
                if not re.fullmatch("[a-f0-9]{64}", digest):
                    raise ValueError("expected SHA-256 of the local operator source")
                yield None, digest
        else:
            for i in range(1, rounds + 1):
                yield (i if i <= 20 else 13 + (i - 21) % capacity), None

    def change(s):
        tmp = src.with_suffix(".tmp")
        tmp.write_text(s)
        tmp.replace(src)
        return hashlib.sha256(s.encode()).hexdigest()

    def emit(event, **data):
        out.write(
            json.dumps(
                dict(event=event, time_s=time.monotonic() - t0, **data), allow_nan=False
            )
            + "\n"
        )
        out.flush()

    import vllm
    from live_graph import require, STOCK

    if (root / "testroot" / "engine").exists():
        require(
            (root / "testroot" / "engine") in Path(vllm.__file__).parents,
            "overlay not loaded",
        )
    require(
        os.environ.get("KERNVANE_DEV_REUSE_CAPTURE_STREAM") == "1",
        "expected opt-in capture stream",
    )
    opts = engine_options(os.environ["MODEL"], tp)

    emit(
        "start",
        opts=opts,
        capacity=capacity,
        limit=limit,
        synthetic=not args.stdin,
        smoke=args.smoke,
        native=args.native,
        sites=args.sites,
        allow_rounded=args.allow_rounded,
        retain_stock=args.retain_stock,
        pinned=os.environ["KERNVANE_DEV_REUSE_CAPTURE_STREAM"],
        engine=vllm.__version__,
    )
    llm = vllm.LLM(**opts)

    def rpc(method, *args):
        require(not llm.llm_engine.has_unfinished_requests(), "not drained")
        rows = sorted(
            llm.collective_rpc(method, args=args, timeout=120), key=lambda x: x["rank"]
        )
        require([r["rank"] for r in rows] == list(range(tp)), "missing rank")
        return rows

    gen = 0

    def check(state, version):
        for b, r in zip(base, state, strict=True):
            require(
                same_model(b, r) and r["generation"] == gen and r["version"] == version,
                "wrong generation or storage",
            )

    def probe(widths, version):
        rows = [run_batch(llm, prompts[:n], 8) for n in widths]
        states = rpc("dev_snapshot")
        check(states, version)
        for s in states:
            require(
                s["revision"] == (0 if version == STOCK else revision(version)),
                "incorrect device revision",
            )
            require(
                not s["page_faults"]
                and s["replay"] == {n: 8 for n in widths}
                and s["device_hits"] == (0 if version == STOCK else 8 * len(widths)),
                "replay verification failed",
            )
        diff = (
            sum(
                a != b
                for r in rows
                for p, q in zip(r["tokens"], gold[r["n"]], strict=True)
                for a, b in zip(p, q, strict=True)
            )
            if gold
            else 0
        )
        return dict(rows=rows, states=states, diff=diff)

    def sample(i):
        emit(
            "rss",
            i=i,
            data=rpc("dev_rss"),
            controller=snap(),
        )

    try:
        base = rpc(
            "dev_boot",
            tp,
            capacity,
            limit,
            args.native,
            args.retain_stock,
            tuple(args.sites),
        )
        spec = base[0]["spec"]
        require(all(row["spec"] == spec for row in base), "incompatible TP targets")
        compiler = NativeCompiler(spec, limit)
        emit("compiler", status=compiler.warm())
        prompts = fixed_prompts(llm)
        mirrors = rpc("resident_arm", True)
        for n in BATCHES:
            run_batch(llm, prompts[:n], 2)
        rpc("dev_snapshot", True)
        gold = {}
        initial = probe(BATCHES, STOCK)
        gold = {r["n"]: r["tokens"] for r in initial["rows"]}
        emit(
            "warm",
            initial=initial,
            base=base,
            mirrors=mirrors,
            clean=rpc("resident_clean"),
        )
        sample(0)
        for site in args.sites:
            src = source_for(site)
            template = src.read_text()
            if not args.stdin:
                key = change(edit(template, 1))
                build = compiler.prepare(key, site)
                votes = rpc("dev_prepare", key, tp - 1, build["ticket"])
                require(
                    [v["ok"] for v in votes] == [True] * (tp - 1) + [False],
                    f"missing veto: {[v.get('reason') for v in votes]}",
                )
                unmodified = rpc("dev_abort")
                check(unmodified, STOCK)
                veto_probe = probe((1, 8), STOCK)
                require(veto_probe["diff"] == 0, "abort affected output")
                emit(
                    "veto",
                    site=site,
                    votes=votes,
                    build=build,
                    states=unmodified,
                    probe=veto_probe,
                    clean=rpc("resident_clean"),
                )
            print("READY", tag, flush=True)
            for i, (number, key) in enumerate(edits(), 1):
                widths = BATCHES if i % 5 == 0 or i == rounds else (1, 8)
                start = time.monotonic()
                if number is not None:
                    key = change(edit(template, number))
                build = compiler.prepare(key, site)
                pre = rpc("dev_prepare", key, -1, build["ticket"])
                if not all(
                    r["ok"]
                    and r["digest"] == key
                    and r["count"] == 1
                    and r["objects"][0]["key"] == build["ticket"]["key"]
                    and not r["events"]
                    and (
                        args.allow_rounded
                        or all(c["unequal"] == 0 for c in r["checks"])
                    )
                    for r in pre
                ):
                    check(rpc("dev_abort"), STOCK)
                    emit(
                        "rejected",
                        site=site,
                        i=i,
                        build=build,
                        pre=pre,
                        clean=rpc("resident_clean"),
                    )
                    if (
                        not args.allow_rounded
                        and all(r["ok"] for r in pre)
                        and any(c["unequal"] for r in pre for c in r["checks"])
                    ):
                        print("REJECTED non-bitwise", i, flush=True)
                        continue
                    if not args.stdin:
                        raise RuntimeError(
                            f"failed rank preflight: {[p.get('reason', '') for p in pre]}"
                        )
                    print("REJECTED", i, flush=True)
                    continue
                swap = rpc("dev_swap", "check", key)
                gen += 1
                check(swap, key + ":check")
                candidate = probe(widths, key + ":check")
                feedback = time.monotonic() - start
                print(
                    "FEEDBACK",
                    site,
                    i,
                    round(feedback, 4),
                    {r["n"]: round(r["decode_tps"], 2) for r in candidate["rows"]},
                    flush=True,
                )
                back = rpc("dev_swap", STOCK, key)
                gen += 1
                check(back, STOCK)
                stock = probe(widths, STOCK)
                clean = rpc("resident_clean")
                require(
                    all(
                        c["verified"] == b["n_params"]
                        for c, b in zip(clean, base, strict=True)
                    ),
                    "byte checks",
                )
                emit(
                    "round",
                    site=site,
                    i=i,
                    number=number,
                    build=build,
                    pre=pre,
                    swap=swap,
                    back=back,
                    candidate=candidate,
                    rollback=stock,
                    clean=clean,
                    feedback=feedback,
                    ready=time.monotonic() - start,
                )
                require(
                    (args.allow_rounded or not candidate["diff"]) and not stock["diff"],
                    "token mismatch",
                )
                if i <= 2 or i % 5 == 0:
                    print(
                        "MEASURE",
                        tag,
                        i,
                        [round(r["delta"]["used"] / 2**20, 3) for r in clean],
                        flush=True,
                    )
                if i == 1 or i % 5 == 0:
                    sample(i)
            if not args.stdin:
                change(template)
        last = rpc("dev_rss", True)
        post = probe(BATCHES, STOCK)
        require(not post["diff"], "post-clean output mismatch")
        emit("drain", data=last, probe=post, clean=rpc("resident_clean"))
        rpc("dev_barrier")
    finally:
        try:
            if not args.stdin and src.read_text() != template:
                change(template)
        finally:
            llm.llm_engine.engine_core.shutdown()
    emit("closed")
    print("PASS", tag, flush=True)


if __name__ == "__main__":
    main()
