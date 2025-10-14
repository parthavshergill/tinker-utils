from __future__ import annotations

from statistics import mean
from typing import List


def check(
    step: int,
    loss: float,
    history: List[float],
    spike_threshold: float = 2.0,
    plateau_eps: float = 1e-3,
    plateau_window: int = 50,
) -> dict:
    """
    Returns: {
        "is_spike": bool,          # loss > spike_threshold * recent_mean
        "is_plateau": bool,        # no improvement in plateau_window steps
        "steps_no_improve": int,
        "prev_loss": float,
        "best_loss": float
    }
    """
    recent = history[-10:] if history else []
    recent_mean = mean(recent) if recent else loss
    is_spike = loss > spike_threshold * recent_mean

    best_loss = min(history) if history else loss

    # steps since last improvement: track last index of improvement
    best_so_far = float("inf")
    last_improve_idx = -1
    for idx, val in enumerate(history):
        if val <= best_so_far - plateau_eps:
            best_so_far = val
            last_improve_idx = idx
    steps_no_improve = (len(history) - 1 - last_improve_idx) if history else 0

    # plateau: no improvement in last plateau_window steps
    is_plateau = steps_no_improve >= plateau_window if plateau_window > 0 else False

    return {
        "is_spike": bool(is_spike),
        "is_plateau": bool(is_plateau),
        "steps_no_improve": steps_no_improve,
        "prev_loss": history[-1] if history else loss,
        "best_loss": best_loss,
    }
