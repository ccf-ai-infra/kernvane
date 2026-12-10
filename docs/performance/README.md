# Public performance dashboard

The GitHub Pages dashboard publishes reviewed experimental measurements.
It does not show real-time status or collect anything from test environments.

## Build and test

From the repository root, use Node.js 20 or newer:

```bash
node --test docs/performance/build.test.mjs
node docs/performance/build.mjs ./public-perf
```

Use a new output directory. Preview its `index.html` through a static HTTP
server. Only `index.html`, `site.css`, and the validated `results.json` are
published.

## Publish measurements

- Copy only reviewed public numbers into `results.json`. Do not import
  benchmark logs, profiler traces, machine or runtime details, test paths,
  raw workloads, or credentials.
- Keep build time, operator latency, and end-to-end throughput distinct.
  Do not report throughput for an operator-only run.
- Add a schema change when publishing a new type of measurement. The current
  schema intentionally rejects unrecognized fields and free-text values.
- Changes go through normal pull request review. The GitHub Actions Pages
  workflow deploys the generated bundle from `main` only.
