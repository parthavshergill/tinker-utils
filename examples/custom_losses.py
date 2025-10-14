"""
Examples of custom loss computations using numpy arrays, and how to log them
with tinker_utils so downstream tools (watch/compare/report) keep working.

These examples do not require the Tinker API. If you have the API,
plug the loss computation into your training loop and write metrics.jsonl.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np
import jsonlines


@dataclass
class StepInputs:
    # Log probabilities per token produced by your model (shape [N])
    logprobs: np.ndarray
    # Binary weights per token indicating whether a token contributes to loss (shape [N])
    weights: np.ndarray


def cross_entropy_weighted(inp: StepInputs) -> float:
    # Negative log-likelihood averaged over active weights
    w = inp.weights.astype(np.float64)
    denom = max(1.0, float(w.sum()))
    return float(-np.dot(inp.logprobs.astype(np.float64), w) / denom)


def mse_on_logprobs(inp: StepInputs, target_logprob: float = -1.0) -> float:
    # Mean squared error of logprobs vs a target value
    diff = inp.logprobs.astype(np.float64) - float(target_logprob)
    return float(np.mean(diff * diff))


def cross_entropy_with_l2(inp: StepInputs, l2_coeff: float = 0.01) -> float:
    # Example: add a simple L2 regularizer on logprobs (illustrative only)
    base = cross_entropy_weighted(inp)
    reg = float(l2_coeff) * float(np.mean(inp.logprobs.astype(np.float64) ** 2))
    return base + reg


def log_metric(path: Path, step: int, loss: float, extra: dict | None = None) -> None:
    rec = {"step": step, "loss": loss}
    if extra:
        rec.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(str(path), mode="a") as w:
        w.write(rec)


if __name__ == "__main__":
    # Demo: generate fake data and log three different custom losses
    run_dir = Path("exp/custom-losses-demo")
    metrics_path = run_dir / "metrics.jsonl"

    rng = np.random.default_rng(seed=0)
    for step in range(1, 6):
        logprobs = rng.normal(loc=-0.7, scale=0.2, size=(64,)).astype(np.float32)
        weights = (rng.uniform(size=(64,)) > 0.3).astype(np.float32)
        inp = StepInputs(logprobs=logprobs, weights=weights)

        loss1 = cross_entropy_weighted(inp)
        loss2 = mse_on_logprobs(inp, target_logprob=-0.8)
        loss3 = cross_entropy_with_l2(inp, l2_coeff=0.01)

        # You would usually choose one loss per step; here we log all for illustration
        log_metric(metrics_path, step, loss1, extra={"loss_name": "nll_weighted"})
        log_metric(metrics_path, step, loss2, extra={"loss_name": "mse_logprobs"})
        log_metric(metrics_path, step, loss3, extra={"loss_name": "nll_l2"})

    print(f"Wrote demo metrics to {metrics_path}")
