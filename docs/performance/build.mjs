// SPDX-License-Identifier: Apache-2.0
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

function fields(value, expected, at) {
  if (
    value === null ||
    typeof value !== "object" ||
    Array.isArray(value) ||
    Object.keys(value).length !== expected.length ||
    !expected.every((field) => Object.hasOwn(value, field))
  ) {
    throw new Error(`Unexpected fields: ${at}`);
  }
  return value;
}

function number(value, at, { min = Number.MIN_VALUE, integral = false } = {}) {
  if (!Number.isFinite(value) || value < min || (integral && !Number.isSafeInteger(value))) {
    throw new Error(`Invalid measure: ${at}`);
  }
  return value;
}

export function validate(data) {
  const root = fields(data, ["schema_version", "bf16_rmsnorm"], "root");
  if (root.schema_version !== 1) throw new Error("Unsupported schema version");
  const run = fields(root.bf16_rmsnorm, ["build_seconds", "parity", "latency_us"], "experiment");
  const builds = fields(run.build_seconds, ["first", "incremental"], "build");
  for (const stage of ["first", "incremental"]) {
    const row = fields(builds[stage], ["extension", "standalone"], stage);
    number(row.extension, stage);
    number(row.standalone, stage);
  }

  const countKeys = ["exact_reference", "exact_formula", "within_tolerance"];
  const parity = fields(run.parity, ["cases", ...countKeys, "max_abs_difference"], "parity");
  number(parity.cases, "cases", { min: 1, integral: true });
  for (const key of countKeys) {
    const count = number(parity[key], key, { min: 0, integral: true });
    if (count > parity.cases) throw new Error("Invalid parity count");
  }
  number(parity.max_abs_difference, "max absolute difference", { min: 0 });

  if (!Array.isArray(run.latency_us) || !run.latency_us.length) throw new Error("Missing latency rows");
  const shapes = new Set();
  for (const entry of run.latency_us) {
    const row = fields(entry, ["rows", "hidden", "reference", "standalone"], "latency");
    number(row.rows, "rows", { min: 1, integral: true });
    number(row.hidden, "hidden", { min: 1, integral: true });
    number(row.reference, "reference latency");
    number(row.standalone, "standalone latency");
    const shape = `${row.rows}x${row.hidden}`;
    if (shapes.has(shape)) throw new Error("Duplicate latency shape");
    shapes.add(shape);
  }
  return root;
}

function render(run) {
  const { extension, standalone } = run.build_seconds.incremental;
  const reduction = (extension / standalone).toFixed(1);
  const p = run.parity;
  const [single] = run.latency_us.filter((row) => row.rows === 1 && row.hidden === 4096);
  const buildMax = Math.max(...Object.values(run.build_seconds).flatMap(Object.values));
  const buildChart = Object.entries(run.build_seconds).map(([stage, values]) => {
    const heading = stage === "first" ? "First build" : "Source edit";
    return `<div class="build-group"><h3>${heading}</h3>
      ${Object.entries(values).map(([kind, value]) => {
        const label = kind === "extension" ? "Decode extension" : "Standalone operator";
        return `<div class="bar-row">
          <span>${label}</span><meter class="${kind}" min="0" max="${buildMax}"
            value="${value}" aria-label="${heading}: ${label}, seconds"></meter>
          <strong>${value.toFixed(2)} s</strong>
        </div>`;
      }).join("")}
    </div>`;
  }).join("");
  const latencyRows = run.latency_us.map((row) => {
    const delta = (100 * (row.standalone / row.reference - 1)).toFixed(1);
    return `<tr><th scope="row">${row.rows} × ${row.hidden}</th>
      <td>${row.reference.toFixed(3)}</td><td>${row.standalone.toFixed(3)}</td>
      <td>${Number(delta) > 0 ? "+" : ""}${delta}%</td></tr>`;
  }).join("\n");
  const singleResult = single
    ? `At 1 × 4096: ${single.standalone.toFixed(3)} µs vs ${single.reference.toFixed(3)} µs for the reference operator.`
    : "See per-shape comparisons below.";

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self'; base-uri 'none'">
  <meta name="description" content="Published benchmark results from the Kernvane project.">
  <title>Kernvane Performance</title>
  <link rel="stylesheet" href="./site.css">
</head>
<body>
  <header class="site-header"><div class="shell header-row">
    <span class="brand">KERNVANE <span> / </span> PERFORMANCE</span>
    <a href="./results.json">Benchmark JSON</a>
  </div></header>
  <main class="shell">
    <section class="intro" aria-labelledby="title">
      <p class="eyebrow">PUBLIC BENCHMARKS <span></span> OPERATOR LAB</p>
      <h1 id="title">BF16 RMSNorm</h1>
      <p>Compiling one operator cuts iteration time. It does not, by itself, make inference faster.</p>
    </section>

    <div class="overview">
      <section class="card">
        <h2>Incremental build</h2>
        <p class="metric accent">${standalone.toFixed(2)} <span>s</span></p>
        <p>${extension.toFixed(2)} s for the extension · ${reduction}× faster to build</p>
      </section>
      <section class="card">
        <h2>Numerical comparison</h2>
        <p class="metric">${p.within_tolerance}<span> / ${p.cases}</span></p>
        <p>Within tolerance against the reference operator</p>
      </section>
      <section class="card">
        <h2>Operator latency</h2>
        <p class="metric">${single ? single.standalone.toFixed(3) : "—"} <span>µs</span></p>
        <p>${singleResult}</p>
      </section>
    </div>

    <div class="comparison">
      <section class="panel" aria-labelledby="build-title">
        <h2 id="build-title">Compile and link</h2>
        <p>Elapsed seconds · lower is better</p>
        ${buildChart}
      </section>
      <section class="panel" aria-labelledby="latency-title">
        <h2 id="latency-title">Execution latency</h2>
        <p>Graph replay median per call · lower is better</p>
        <table aria-label="RMSNorm execution latency in microseconds">
          <thead><tr><th scope="col">Shape</th><th scope="col">Ref. µs</th>
            <th scope="col">Standalone µs</th><th scope="col">Δ</th></tr></thead>
          <tbody>${latencyRows}</tbody>
        </table>
      </section>
    </div>

    <section class="panel methodology" aria-labelledby="scope-title">
      <h2 id="scope-title">Measurement scope</h2>
      <ul>
        <li>Incremental timing uses a comment-only source edit. It measures compiling and linking, not loading a model.</li>
        <li>Numerical checks use five shapes and two fixed seeds. Bitwise matches: ${p.exact_formula}/${p.cases} against
          the FP32 formula cast to BF16; ${p.exact_reference}/${p.cases} against the reference operator.
          Max absolute difference from the reference: ${p.max_abs_difference.toFixed(9)}.</li>
        <li>This is an operator-only benchmark. No end-to-end Prefill or Decode TPS was measured.</li>
      </ul>
    </section>
  </main>
  <footer class="shell">Kernvane · Published experimental results</footer>
</body>
</html>
`;
}

export async function build(output, input = new URL("./results.json", import.meta.url)) {
  const data = validate(JSON.parse(await readFile(input, "utf8")));
  const css = await readFile(new URL("./site.css", import.meta.url), "utf8");
  // Require a new directory so no pre-existing files can enter the artifact.
  await mkdir(output);
  await Promise.all([
    writeFile(resolve(output, "index.html"), render(data.bf16_rmsnorm), { flag: "wx" }),
    writeFile(resolve(output, "site.css"), css, { flag: "wx" }),
    writeFile(resolve(output, "results.json"), JSON.stringify(data, null, 2) + "\n", { flag: "wx" }),
  ]);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (process.argv.length !== 3) throw new Error("Usage: node build.mjs <new-output-directory>");
  await build(resolve(process.argv[2]));
}
