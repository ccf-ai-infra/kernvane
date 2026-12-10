// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { build, validate } from "./build.mjs";

const sample = JSON.parse(await readFile(new URL("./results.json", import.meta.url), "utf8"));

test("only the published numeric benchmark schema is accepted", () => {
  assert.equal(validate(sample), sample);
  const extras = [
    (data) => { data.host = "private metadata"; },
    (data) => { data.bf16_rmsnorm.parity.note = "private metadata"; },
    (data) => { data.bf16_rmsnorm.latency_us[0].checkpoint = "private metadata"; },
    (data) => { data.bf16_rmsnorm.build_seconds.first.standalone = "private metadata"; },
    (data) => { data.bf16_rmsnorm.parity.within_tolerance = 11; },
    (data) => { data.bf16_rmsnorm.latency_us[0].reference = 0; },
    (data) => { data.bf16_rmsnorm.latency_us.push(data.bf16_rmsnorm.latency_us[0]); },
  ];
  for (const change of extras) {
    const data = structuredClone(sample);
    change(data);
    assert.throws(() => validate(data));
  }
});

test("build emits exactly three static public assets", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "kernvane-perf-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const output = join(root, "public");
  await build(output);
  assert.deepEqual((await readdir(output)).sort(), ["index.html", "results.json", "site.css"]);
  assert.deepEqual(JSON.parse(await readFile(join(output, "results.json"), "utf8")), sample);
  const html = await readFile(join(output, "index.html"), "utf8");
  assert.match(html, /4\.47 <span>s<\/span>/);
  assert.match(html, /No end-to-end Prefill or Decode TPS was measured/);
  assert.doesNotMatch(html, /https?:\/\/|<script\b|<iframe\b/);
  await assert.rejects(build(output), { code: "EEXIST" });

  const input = join(root, "raw.json");
  const data = structuredClone(sample);
  data.bf16_rmsnorm.raw_log = "private metadata";
  await writeFile(input, JSON.stringify(data));
  await assert.rejects(build(join(root, "rejected"), input), /Unexpected fields/);
  assert.deepEqual((await readdir(root)).sort(), ["public", "raw.json"]);
});
