# Tinker Utilities Cookbook

This cookbook shows two clear usage modes:

- Python-first: use the `tinker_utils` library directly (no subprocess)
- CLI-first: use `tku` commands in shell pipelines with structured JSON

Examples are inspired by flows in `tinker-api-reference.txt`.

## Conventions

- Run directory layout (per experiment):
  - `metrics.jsonl` — append metrics per step
  - `checkpoints.jsonl` — record saved checkpoints
  - `.tku/state.json` — auto-updated by some `tku` commands
- Config precedence: CLI overrides → `TKU_*` env → `tku.toml` → defaults

## 1) Python-first supervised fine-tuning with checkpointing

Below is a simplified training loop using the Tinker `TrainingClient`, with decisions handled by the `tinker_utils` library (no subprocess).

```python
import os
from pathlib import Path
import numpy as np
import tinker
from tinker import types
from tinker_utils.loss import check as loss_check
from tinker_utils.checkpoint import is_best, record
from tinker_utils.jsonl import append as jsonl_append, read_all as jsonl_read_all

run_dir = Path("exp/piglatin"); run_dir.mkdir(parents=True, exist_ok=True)
metrics_path = run_dir / "metrics.jsonl"
ckpts_path = run_dir / "checkpoints.jsonl"
os.environ.setdefault("TKU_RUN_DIR", str(run_dir))  # enables optional state updates by some CLIs

service_client = tinker.ServiceClient()
training_client = service_client.create_lora_training_client(base_model="Qwen/Qwen3-30B-A3B-Base")
tokenizer = training_client.get_tokenizer()

def process_example(example: dict, tokenizer) -> types.Datum:
    prompt = f"English: {example['input']}\nPig Latin:"
    ptoks = tokenizer.encode(prompt, add_special_tokens=True)
    pwei = [0] * len(ptoks)
    ctoks = tokenizer.encode(f" {example['output']}\n\n", add_special_tokens=False)
    cwei = [1] * len(ctoks)
    tokens = ptoks + ctoks
    weights = pwei + cwei
    input_tokens = tokens[:-1]
    target_tokens = tokens[1:]
    weights = weights[1:]
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens=input_tokens),
        loss_fn_inputs=dict(weights=weights, target_tokens=target_tokens),
    )

examples = [
    {"input": "banana split", "output": "anana-bay plit-say"},
    {"input": "coding wizard", "output": "oding-cay izard-way"},
]
processed = [process_example(ex, tokenizer) for ex in examples]

best_path = None
for step in range(1, 101):
    fwdbwd = training_client.forward_backward(processed, "cross_entropy").result()
    training_client.optim_step(types.AdamParams(learning_rate=1e-4)).result()

    logprobs = np.concatenate([o['logprobs'].tolist() for o in fwdbwd.loss_fn_outputs])
    weights = np.concatenate([ex.loss_fn_inputs['weights'].tolist() for ex in processed])
    loss = float(-np.dot(logprobs, weights) / max(1, weights.sum()))

    # Include optional fields: step_time (s) and batch_tokens for richer comparisons
    jsonl_append(str(metrics_path), {"step": step, "loss": loss, "step_time": 0.5})  # add batch_tokens if measured

    hist = jsonl_read_all(str(metrics_path))
    hist_losses = [m["loss"] for m in hist[-50:] if "loss" in m]
    health = loss_check(step=step, loss=loss, history=hist_losses)
    if health["is_spike"]:
        print("Warning: spike detected; consider adjusting LR")

    if is_best(loss=loss, ckpts_path=str(ckpts_path), metric="loss", criterion="min"):
        saved = training_client.save_state(name=f"{step:04d}").result().path
        record(step=step, path=saved, metrics={"loss": loss}, ckpts_path=str(ckpts_path))
        best_path = saved

print("Best checkpoint:", best_path)
```

Notes:
- `loss check` updates `.tku/state.json` status when `TKU_RUN_DIR` is set.
- `ckpt record` updates `.tku/state.json` with `last_checkpoint_step` automatically.
- All JSONL readers skip malformed lines (e.g., if the process dies mid-write), preventing downstream crashes.

## 2) Resuming training (Python-first)

```python
from pathlib import Path
from tinker_utils.resume import latest

run_dir = Path("exp/piglatin")
ckpts_path = run_dir / "checkpoints.jsonl"
info = latest(str(ckpts_path), strategy="latest")
if info:
    resume_path = info["path"]
    # training_client.load_state(resume_path)
```

## 3) CLI-first: real-time monitoring and alerts

- One-shot read of last metrics line:
  - `python -m tku.cli --format json watch --path exp/piglatin/metrics.jsonl --metrics step,loss`

- Wait for file changes with a timeout:
  - `python -m tku.cli --format json watch --path exp/piglatin/metrics.jsonl --wait-for-change --timeout 60`

- Validate against a TOML ruleset (early stopping guards):
  - `python -m tku.cli --format json validate metrics --path exp/piglatin/metrics.jsonl --rules rules.toml`

## 4) CLI-first: comparing runs and reporting

- Compare experiments:
  - `python -m tku.cli --format json compare summary --runs '{"exp":"exp/piglatin/metrics.jsonl","base":"exp/baseline/metrics.jsonl"}'`
  - `python -m tku.cli --format json compare best --runs '{"exp":"exp/piglatin/metrics.jsonl","base":"exp/baseline/metrics.jsonl"}'`

- Generate a report:
  - `python -m tku.cli --format json report make --run-dir exp/piglatin --out-md exp/piglatin/REPORT.md --out-json exp/piglatin/report.json`

- Custom ranking with a Python function:
  - Create `my_sort.py`:
    ```python
    def loss_then_time(summary: dict) -> tuple:
        # Prefer best_loss first, then shorter wall_time
        return (summary.get("best_loss", float("inf")), summary.get("wall_time", float("inf")))
    ```
  - Run with `--custom-fn my_sort:loss_then_time`:
    ```bash
    python -m tku.cli --format json compare summary \
      --runs '{"exp":"exp/piglatin/metrics.jsonl","base":"exp/baseline/metrics.jsonl"}' \
      --custom-fn my_sort:loss_then_time
    ```

## 5) Configuration cookbook

- Global defaults via `tku.toml`:

```toml
[ckpt]
metric = "loss"
criterion = "min"

[loss]
plateau_window = 50

[compare]
metric = "loss"
mode = "min"
```

- Env overrides (highest precedence after CLI):
  - `export TKU_CKPT_METRIC=accuracy`
  - `export TKU_LOSS_PLATEAU_WINDOW=10`

- Inspect effective config:
  - `python -m tku.cli --format json config show --section ckpt`

## 6) Library-first quick examples

```python
from tinker_utils.checkpoint import is_best, record
from tinker_utils.loss import check as loss_check
from tinker_utils.jsonl import append as jsonl_append, read_all as jsonl_read_all

ok = is_best(loss=0.99, ckpts_path="exp/checkpoints.jsonl")
record(step=120, path="tinker://model/ckpt-0120", metrics={"loss":0.99}, ckpts_path="exp/checkpoints.jsonl")
jsonl_append("exp/metrics.jsonl", {"step": 120, "loss": 0.99})
last5 = jsonl_read_all("exp/metrics.jsonl")[-5:]
status = loss_check(step=121, loss=0.98, history=[m.get("loss", 0.0) for m in last5])

# Compute padding stats for a batch to log extra metrics
from tinker_utils.batch import padding_stats
stats = padding_stats([128, 512, 256])
# stats -> {"batch_tokens": 896, "pad_ratio": 0.333333, "max_len": 512, "mean_len": 298.666...}

## 7) Custom loss functions

There are two common patterns to customize losses:

- Python-first (no server integration): compute your loss locally and log it to `metrics.jsonl`.
- Server-side (Tinker API): define a loss function with the expected signature and register it.

Python-first example (see `examples/custom_losses.py`):

```python
from dataclasses import dataclass
import numpy as np

@dataclass
class StepInputs:
    logprobs: np.ndarray
    weights: np.ndarray  # 0/1 per token

def cross_entropy_weighted(inp: StepInputs) -> float:
    w = inp.weights.astype(np.float64)
    denom = max(1.0, float(w.sum()))
    return float(-np.dot(inp.logprobs.astype(np.float64), w) / denom)

# In your loop, compute a loss and append to metrics.jsonl as usual.
```

Server-side template (see `examples/custom_loss_torch_template.py`):

```python
def my_custom_loss(data, logprobs):
    # Return (loss_tensor, scalars_dict)
    ...
```

After logging metrics with your custom loss under the `loss` key, all CLI tools
(`watch`, `compare`, `report`, `validate`) work unchanged.
```

## 7) Validation rules for early stopping

Create `rules.toml`:

```toml
[rules]
max_loss = 2.0
min_accuracy = 0.5
allow_nan = false
max_steps_no_improve = 100
```

Run:

```bash
python -m tku.cli --format json validate metrics --path exp/piglatin/metrics.jsonl --rules rules.toml
```
