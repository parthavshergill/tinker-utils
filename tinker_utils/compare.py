from __future__ import annotations

from typing import Dict, List, Optional

from .dynload import load_callable
from .jsonl import read_all


def _summarize_one(run_id: str, path: str, metric: str, mode: str) -> Dict:
    items = read_all(path)
    steps = len(items)
    final = items[-1] if items else {}
    values = [it.get(metric) for it in items if metric in it]
    best_val = None
    if values:
        best_val = min(values) if mode == "min" else max(values)
    wall_time = sum(float(it.get("step_time", 0.0)) for it in items)
    tokens = sum(int(it.get("batch_tokens", 0)) for it in items)
    eff_tps = None
    denom = wall_time if wall_time > 0 else None
    if denom and tokens:
        eff_tps = tokens / denom
    out = {
        "run_id": run_id,
        "final_loss": final.get(metric) if final else None,
        "best_loss": best_val,
        "steps": steps,
        "wall_time": wall_time,
    }
    if eff_tps is not None:
        out["effective_tokens_per_sec"] = eff_tps
    return out


def summary(
    run_files: Dict[str, str],
    metric: str = "loss",
    mode: str = "min",
    custom_fn: Optional[str] = None,
) -> List[Dict]:
    runs = [
        _summarize_one(run_id, path, metric=metric, mode=mode) for run_id, path in run_files.items()
    ]
    if custom_fn is not None:
        fb = lambda s: s.get("best_loss", float("inf"))  # noqa: E731
        key_fn = load_callable(custom_fn, fb)
        runs.sort(key=lambda s: key_fn(s))
    else:
        runs.sort(key=lambda s: (s.get("best_loss", float("inf"))), reverse=(mode == "max"))
    return runs


def best_run(
    run_files: Dict[str, str],
    metric: str = "loss",
    mode: str = "min",
) -> Dict:
    runs = summary(run_files, metric=metric, mode=mode)
    return runs[0] if runs else {}
