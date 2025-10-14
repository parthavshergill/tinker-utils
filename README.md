Tinker Utilities (tku)

Command‑line utilities and a Python library for training runs. It helps you:
- Decide and record checkpoints
- Check loss health and resume training
- Compare runs and pick winners
- Generate reports, watch metrics, and validate rules

Install
- Base: `pip install -e .`
- Dev: `pip install -e .[dev]`

One‑Minute Demo
- Run the end‑to‑end script which synthesizes two runs, records checkpoints, compares them, and generates a report:
- `python examples/full_demo.py`

Essentials (CLI)
- Best checkpoint decision:
  - `python -m tku.cli --format json ckpt is-best --loss 0.982 --ckpts exp/checkpoints.jsonl`
- Record a checkpoint:
  - `python -m tku.cli ckpt record --step 847 --path ckpt/847 --metrics '{"loss":0.982}' --ckpts exp/checkpoints.jsonl`
- Loss health check:
  - `python -m tku.cli --format json loss check --step 120 --loss 1.23 --history '[1.0,0.99,0.98]'`
- Resume from last/best:
  - `python -m tku.cli --format json resume --ckpts exp/checkpoints.jsonl --strategy latest`
- Compare runs (adds tokens/sec if `batch_tokens` and `step_time` are present):
  - `python -m tku.cli --format json compare summary --runs '{"exp":"exp/metrics.jsonl","base":"base/metrics.jsonl"}'`
- Generate a report:
  - `python -m tku.cli --format json report make --run-dir exp/demo-runA --out-md exp/demo-runA/REPORT.md --out-json exp/demo-runA/report.json`
- Watch last metrics record:
  - `python -m tku.cli --format json watch --path exp/metrics.jsonl --metrics step,loss`
- Validate against rules:
  - `python -m tku.cli --format json validate metrics --path exp/metrics.jsonl --rules rules.toml`

Config
- Precedence: CLI overrides → `TKU_*` env → `tku.toml` → built‑in defaults.
- Example: see `examples/tku.toml.example`.

Crash‑Tolerant Logging
- All JSONL readers skip malformed/truncated lines with a warning. This prevents downstream tools from crashing after abrupt termination.

More
- Cookbook: `docs/COOKBOOK.md`
- Schemas: `docs/SCHEMA.md`

