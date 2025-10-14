"""
Full demonstration script for tinker-utils (tku).

Creates two synthetic runs with metrics and checkpoints and exercises the
Python library APIs end-to-end (checkpoint/loss/resume/compare/report/watch).
This script is self-contained and safe to run.

Run: python examples/full_demo.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import jsonlines

from tinker_utils.checkpoint import is_best, record, best as best_ckpt
from tinker_utils.compare import best_run, summary
from tinker_utils.jsonl import append as jsonl_append, safe_iter
from tinker_utils.report import make as make_report
from tinker_utils.resume import latest as resume_latest


def _write_run(run_dir: Path, losses: list[float]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = run_dir / "metrics.jsonl"
    ckpts = run_dir / "checkpoints.jsonl"
    # Optional: config gets embedded in reports if present
    (run_dir / "config.json").write_text(json.dumps({"lr": 1e-4}))

    for step, loss in enumerate(losses, start=1):
        # Include optional fields for richer comparisons
        jsonl_append(
            str(metrics), {"step": step, "loss": loss, "step_time": 0.1, "batch_tokens": 100}
        )
        if is_best(loss=loss, ckpts_path=str(ckpts)):
            record(step=step, path=f"ckpt/{step}", metrics={"loss": loss}, ckpts_path=str(ckpts))


def _watch_last(path: Path) -> dict:
    items = list(safe_iter(str(path)))
    return items[-1] if items else {}


def _validate_simple(path: Path, max_loss: float = 2.0, allow_nan: bool = False) -> dict:
    """Simple library-only validation example.

    Returns {"ok": bool, "message": str | None}
    """
    import math

    items = list(safe_iter(str(path)))
    losses = [x.get("loss") for x in items if isinstance(x.get("loss"), (int, float))]
    if not allow_nan:
        for rec in items:
            for v in rec.values():
                if isinstance(v, float) and math.isnan(v):
                    return {"ok": False, "message": "NaN detected"}
    if any(l is not None and l > max_loss for l in losses):
        return {"ok": False, "message": f"loss exceeded max_loss {max_loss}"}
    return {"ok": True}


def main() -> None:
    base = Path("exp") / "full-demo"
    run_a = base / "runA"
    run_b = base / "runB"
    # Make it easy for CLI commands to update state if they want to
    os.environ.setdefault("TKU_RUN_DIR", str(run_a))

    # Synthesize runs: A improves more than B
    _write_run(run_a, [1.2, 1.0, 0.95, 0.92, 0.90, 0.89])
    _write_run(run_b, [1.1, 1.05, 1.02, 1.00, 0.99, 0.98])

    print("== Library APIs ==")
    # Resume helpers
    latest = resume_latest(str(run_a / "checkpoints.jsonl"), strategy="latest")
    print("Latest ckpt (A):", latest)
    print("Best ckpt (A):", best_ckpt(str(run_a / "checkpoints.jsonl")))

    # Compare
    runs = {"A": str(run_a / "metrics.jsonl"), "B": str(run_b / "metrics.jsonl")}
    summ = summary(runs)
    print("Compare summary:", summ)
    print("Best run:", best_run(runs))

    # Report
    out_md = str(run_a / "REPORT.md")
    out_json = str(run_a / "report.json")
    rep = make_report(str(run_a), out_md, out_json)
    print("Report:", rep)

    print("\n== Library-only equivalents ==")
    # Watch last valid metrics line (like `tku watch`)
    last = _watch_last(run_a / "metrics.jsonl")
    print("watch (last record):", {k: last.get(k) for k in ("step", "loss")})

    # Best run already printed above via library compare.best_run
    print("compare best (lib):", best_run(runs))

    # Validate metrics using a simple library-only function
    print("validate (simple lib check):", _validate_simple(run_a / "metrics.jsonl"))

    print("\nDone. Outputs:")
    print("- Run A dir:", run_a)
    print("- Run B dir:", run_b)
    print("- Report:", out_md, out_json)


if __name__ == "__main__":
    main()
