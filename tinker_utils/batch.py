from __future__ import annotations

from typing import List, Dict, Any


def padding_stats(token_lengths: List[int]) -> Dict[str, Any]:
    if not token_lengths:
        return {"batch_tokens": 0, "pad_ratio": 0.0, "max_len": 0, "mean_len": 0.0}
    n = len(token_lengths)
    total = sum(token_lengths)
    mx = max(token_lengths)
    pad_total = mx * n - total
    denom = mx * n if mx > 0 else 1
    pad_ratio = pad_total / denom
    return {
        "batch_tokens": total,
        "pad_ratio": round(pad_ratio, 6),
        "max_len": mx,
        "mean_len": sum(token_lengths) / n,
    }
