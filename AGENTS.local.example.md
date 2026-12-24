# Local Agent Environment Notes (Template)

Copy this file to `AGENTS.local.md` (gitignored) and fill in your local or team
cluster details so AI agents start every session with the right runtime context.

> **Privacy rule**: Never commit `AGENTS.local.md`, and never copy internal IPs,
> private hostnames, local filesystem paths, or credentials into tracked files,
> commit messages, or pull requests.

## Target Hosts

- **Primary 8-GPU node**: `<ssh-alias>`
    - GPU / Topology: `8x MetaX C550 (64 GiB HBM), MetaXLink`
    - NIC / RDMA: `<ib_mlx5 | roce | none>`
    - Python venv: `<path/to/venv/bin/python>`
    - MACA SDK env: `MACA_PATH=/opt/maca`, `MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin`
    - Safe test port range: `18100-18199`
    - Notes: `<shared vs dedicated, restrictions, known quirks>`

## Local Model Directories

- `Sage-S2.1-Flash-W8A8`: `<path/to/Sage-S2.1-Flash-W8A8>`
- `DeepSeek-V4.1-Flash-W4A8`: `<path/to/DeepSeek-V4.1-Flash-W4A8>`

## Default Benchmark Workflow

1. Check GPU health (`mx-smi`) before and after multi-GPU runs.
2. Snapshot the sanitized runtime fingerprint:
   `python tools/kernvane.py env-check`
3. Start from a validated serve preset instead of hand-assembling flags:
   `python tools/kernvane.py serve --model <model-path> --profile <profile> --dry-run`
4. Record every completed A/B run (wins and disproved hypotheses alike) with:
   `python tools/kernvane.py record-exp ...`
