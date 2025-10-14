from pathlib import Path
from typing import List

from tinker_utils.compare import best_run, summary
import jsonlines


def _write_run(path: Path, losses: List[float]) -> None:
    with jsonlines.open(str(path), mode="a") as w:
        for l in losses:
            w.write({"loss": l, "step_time": 0.1, "batch_tokens": 100})


def test_summary_basic(tmp_path: Path):
    r1 = tmp_path / "run1.jsonl"
    r2 = tmp_path / "run2.jsonl"
    _write_run(r1, [1.2, 1.0, 0.9])
    _write_run(r2, [1.1, 1.05, 1.0])
    res = summary({"run1": str(r1), "run2": str(r2)})
    assert len(res) == 2
    # Contains keys
    for r in res:
        assert {"run_id", "final_loss", "best_loss", "steps", "wall_time"}.issubset(r.keys())
        assert "effective_tokens_per_sec" in r


def test_best_run(tmp_path: Path):
    r1 = tmp_path / "run1.jsonl"
    r2 = tmp_path / "run2.jsonl"
    _write_run(r1, [1.2, 1.0, 0.9])
    _write_run(r2, [1.1, 1.05, 1.0])
    res = best_run({"run1": str(r1), "run2": str(r2)})
    # run1 best_loss is 0.9; run2 best_loss is 1.0 → run1 wins (min)
    assert res["run_id"] == "run1"


def test_missing_fields(tmp_path: Path):
    r1 = tmp_path / "run1.jsonl"
    # Missing optional fields on purpose
    _write_run(r1, [1.2, 1.0, 0.9])
    res = summary({"run1": str(r1)})
    assert res and res[0]["steps"] == 3 and "wall_time" in res[0]
