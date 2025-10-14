# JSONL Schemas

This document outlines the minimal expected shapes for JSON Lines files used by `tku`.

## Checkpoints (`checkpoints.jsonl`)

- Each line: a JSON object with at least:
  - `step`: integer
  - `path`: string
  - `timestamp`: float (seconds since epoch)
  - Additional metrics (e.g., `loss`, `accuracy`) as needed

Example:

```
{"step": 847, "path": "ckpt/847", "timestamp": 1700000000.0, "loss": 0.982}
```

## Metrics (`metrics.jsonl`)

- Each line: a JSON object representing training metrics at a step. Common fields:
  - `step`: integer
  - `loss`: float
  - `accuracy`: float (optional)
  - `step_time`: float seconds for the step (optional)
  - `batch_tokens`: int tokens processed in the step (optional)

Notes:
- Malformed lines are skipped with a warning to stderr.
- JSONL is append-only; tools read and process in a streaming manner.

