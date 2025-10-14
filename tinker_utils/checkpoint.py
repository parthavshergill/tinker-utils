from __future__ import annotations

import time
from typing import Any, Optional, List, Dict

from .dynload import load_callable
from .jsonl import read_all, append


def is_best(
    loss: float,
    ckpts_path: str,
    metric: str = "loss",
    criterion: str = "min",
    custom_fn: Optional[str] = None,
) -> bool:
    """
    Check if this loss is the best seen so far.

    Custom fn signature: fn(value: float, history: list[dict], meta: dict) -> bool
    """
    history: List[Dict] = read_all(ckpts_path)
    if custom_fn is not None:

        def _fb(value, history, meta):
            return _default_is_best(value, history, metric, criterion)

        fn = load_callable(custom_fn, _fb)
        return bool(fn(loss, history, {"metric": metric, "criterion": criterion}))
    return _default_is_best(loss, history, metric, criterion)


def _default_is_best(value: float, history: List[Dict], metric: str, criterion: str) -> bool:
    if not history:
        return True
    vals = [h.get(metric) for h in history if metric in h]
    if not vals:
        return True
    if criterion == "min":
        return value < min(vals)
    elif criterion == "max":
        return value > max(vals)
    else:
        raise ValueError(f"Unknown criterion: {criterion}")


def record(step: int, path: str, metrics: Dict, ckpts_path: str) -> None:
    """Append checkpoint record to JSONL with timestamp."""
    obj: Dict[str, Any] = {"step": step, "path": path, "timestamp": time.time()}
    obj.update(metrics or {})
    append(ckpts_path, obj)


def best(ckpts_path: str, metric: str = "loss", criterion: str = "min") -> Optional[Dict]:
    """Return best checkpoint by metric, or None if empty."""
    history = [h for h in read_all(ckpts_path) if metric in h]
    if not history:
        return None
    if criterion == "min":
        return min(history, key=lambda x: x.get(metric))
    elif criterion == "max":
        return max(history, key=lambda x: x.get(metric))
    else:
        raise ValueError(f"Unknown criterion: {criterion}")
