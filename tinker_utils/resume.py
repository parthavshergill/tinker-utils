from __future__ import annotations

from typing import Optional, Dict, List

from .checkpoint import best as best_ckpt
from .dynload import load_callable
from .jsonl import read_all


def latest(
    ckpts_path: str,
    strategy: str = "latest",
    custom_fn: Optional[str] = None,
) -> Optional[Dict]:
    """
    Return checkpoint to resume from.

    strategy="latest": last by timestamp
    strategy="best": use checkpoint.best()
    custom_fn: fn(checkpoints: list[dict], meta: dict) -> dict | None
    """
    checkpoints: List[Dict] = read_all(ckpts_path)
    if not checkpoints:
        return None
    if custom_fn is not None:
        fb = lambda checkpoints, meta: checkpoints[-1] if checkpoints else None  # noqa: E731
        fn = load_callable(custom_fn, fb)
        return fn(checkpoints, {"strategy": strategy})
    if strategy == "latest":
        checkpoints.sort(key=lambda x: x.get("timestamp", 0.0))
        return checkpoints[-1]
    if strategy == "best":
        return best_ckpt(ckpts_path)
    raise ValueError(f"Unknown strategy: {strategy}")
