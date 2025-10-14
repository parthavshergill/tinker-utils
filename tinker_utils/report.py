from __future__ import annotations

import json
import os
from typing import Any, Optional, List, Dict
import tempfile

from .checkpoint import best as best_ckpt
from .jsonl import read_all


def _atomic_write(path: str, data: str) -> None:
    dirpath = os.path.dirname(path) or "."
    os.makedirs(dirpath, exist_ok=True)
    tmp_file = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dirpath, delete=False) as f:
            tmp_file = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, path)
    finally:
        if tmp_file and os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except Exception:
                pass


def _summarize_metrics(metrics_path: str) -> Dict:
    items = read_all(metrics_path)
    steps = len(items)
    final = items[-1] if items else {}
    losses = [it.get("loss") for it in items if "loss" in it]
    best_loss = min(losses) if losses else None
    wall_time = sum(float(it.get("step_time", 0.0)) for it in items)
    return {
        "final_loss": final.get("loss"),
        "best_loss": best_loss,
        "steps": steps,
        "wall_time": wall_time,
    }


def make(
    run_dir: str,
    out_md: str,
    out_json: str,
    sections: Optional[List[str]] = None,
    include: Optional[List[str]] = None,
) -> Dict:
    sections = sections or ["summary", "best_ckpt", "time", "config"]
    data: Dict[str, Any] = {"run_dir": run_dir}

    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    ckpts_path = os.path.join(run_dir, "checkpoints.jsonl")
    config_path = os.path.join(run_dir, "config.json")

    md_parts: List[str] = [f"# Report for {run_dir}"]

    if "summary" in sections and os.path.exists(metrics_path):
        summ = _summarize_metrics(metrics_path)
        data.update(summ)
        md_parts.append("## Summary")
        md_parts.append(f"Final loss: {summ.get('final_loss')}")
        md_parts.append(f"Best loss: {summ.get('best_loss')}")
        md_parts.append(f"Steps: {summ.get('steps')}")

    if "best_ckpt" in sections and os.path.exists(ckpts_path):
        best = best_ckpt(ckpts_path) or {}
        data["best_ckpt"] = best
        md_parts.append("## Best Checkpoint")
        if best:
            md_parts.append(f"Step: {best.get('step')} Path: {best.get('path')}")
        else:
            md_parts.append("None")

    if "time" in sections and os.path.exists(metrics_path):
        wall_time = data.get("wall_time")
        if wall_time is None:
            wall_time = _summarize_metrics(metrics_path)["wall_time"]
            data["wall_time"] = wall_time
        md_parts.append("## Time")
        md_parts.append(f"Wall time (s): {wall_time}")

    if "config" in sections and os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            data["config"] = cfg
            md_parts.append("## Config")
            md_parts.append("```json")
            md_parts.append(json.dumps(cfg))
            md_parts.append("```")
        except Exception:
            pass

    # Write files atomically
    _atomic_write(out_md, "\n".join(md_parts) + "\n")
    _atomic_write(out_json, json.dumps(data))

    return {"status": "ok", "files": [out_md, out_json]}
