# Tinker Utilities (tku)

Command-line utilities and Python library for training runs. Provides checkpoint decisions, loss health checks, run comparisons, reporting, and more. All commands return structured JSON by default and embrace Unix-style composability.

Highlights:
- Crash-tolerant JSONL reads: tools skip malformed/truncated lines rather than crashing, useful after abrupt run termination.
- Config precedence: CLI overrides → `TKU_*` env vars → `tku.toml` → built-in defaults.
- Helpful extras: atomic report/state writes, watch/validate utilities, and effective tokens/sec in comparisons when `batch_tokens` and `step_time` are present.

## Install

- Base install:
  - `pip install -e .`
- Dev and tests:
  - `pip install -e .[dev]`
`jsonlines` is a required dependency and is used for all JSONL I/O.

## Quickstart

- Decide if a checkpoint is the best so far:
  - `python -m tku.cli --format json ckpt is-best --loss 0.982 --ckpts exp/checkpoints.jsonl`

- Record a checkpoint:
  - `python -m tku.cli ckpt record --step 847 --path ckpt/847 --metrics '{"loss":0.982}' --ckpts exp/checkpoints.jsonl`

- Check loss health:
  - `python -m tku.cli loss check --step 120 --loss 1.23 --history '[1.0,0.99,0.98]'`

- Compare runs:
  - `python -m tku.cli compare summary --runs '{"exp":"exp/metrics.jsonl","base":"base/metrics.jsonl"}'`
    - If your metrics include `batch_tokens` and `step_time`, the summary includes `effective_tokens_per_sec`.

- Show effective config for a section:
  - `python -m tku.cli config show --section ckpt`

## JSONL Helpers

To reduce boilerplate, the library exposes minimal JSONL helpers:

- `tinker_utils.jsonl.append(path, obj)` — append one record
- `tinker_utils.jsonl.read_all(path)` — read all records (missing file → `[]`)
- `tinker_utils.jsonl.tail(path, n)` — last N records
- `tinker_utils.jsonl.safe_iter(path)` — iterate while skipping malformed lines with a warning

These are used throughout the repo for consistent, predictable behavior.

## Configuration

Precedence: CLI overrides → `TKU_*` env vars → `tku.toml` → built-in defaults.
Search paths for `tku.toml`: `./tku.toml`, `$XDG_CONFIG_HOME/tku/tku.toml`, `~/.config/tku/tku.toml`.

Examples are in `examples/tku.toml.example`.
Add this to include compare defaults:

```
[compare]
metric = "loss"
mode = "min"
```

## Development

- Run tests: `python -m pytest -v`
- Format/lint: `black .` and `ruff .`

## JSON Lines

The project uses the `jsonlines` library for reading and writing JSONL files.
Readers are tolerant to partial/malformed lines by design, printing a warning and skipping the bad line.
