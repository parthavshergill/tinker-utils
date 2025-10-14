from __future__ import annotations

import json
from pathlib import Path

import jsonlines
from tinker_utils.report import make


def test_full_report(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metrics = run_dir / "metrics.jsonl"
    ckpts = run_dir / "checkpoints.jsonl"
    (run_dir / "config.json").write_text(json.dumps({"lr": 1e-4}))
    with jsonlines.open(str(metrics), mode="a") as w:
        for l in [1.2, 1.0, 0.9]:
            w.write({"loss": l, "step_time": 0.1})
    with jsonlines.open(str(ckpts), mode="a") as w:
        w.write({"step": 1, "path": "ckpt/1", "loss": 1.2})
        w.write({"step": 2, "path": "ckpt/2", "loss": 0.9})
    out_md = str(tmp_path / "REPORT.md")
    out_json = str(tmp_path / "report.json")
    res = make(str(run_dir), out_md, out_json)
    assert res["status"] == "ok"
    assert Path(out_md).is_file() and Path(out_json).is_file()
    doc = json.loads(Path(out_json).read_text())
    assert doc["best_loss"] == 0.9
    assert doc["best_ckpt"]["step"] == 2


def test_missing_optional_files(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metrics = run_dir / "metrics.jsonl"
    with jsonlines.open(str(metrics), mode="a") as w:
        for l in [1.2, 1.0, 0.9]:
            w.write({"loss": l})
    out_md = str(tmp_path / "REPORT.md")
    out_json = str(tmp_path / "report.json")
    res = make(str(run_dir), out_md, out_json)
    assert res["status"] == "ok"


def test_atomic_write(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metrics = run_dir / "metrics.jsonl"
    with jsonlines.open(str(metrics), mode="a") as w:
        w.write({"loss": 1.0})
    out_md = str(tmp_path / "REPORT.md")
    out_json = str(tmp_path / "report.json")
    make(str(run_dir), out_md, out_json)
    # Tmp files should be cleaned up
    assert not Path(out_md + ".tmp").exists()
    assert not Path(out_json + ".tmp").exists()
