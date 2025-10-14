import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, List

import jsonlines


def run_cli(args: List[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tku.cli", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
    )


def test_compare_summary_cli(tmp_path: Path):
    r1 = tmp_path / "run1.jsonl"
    r2 = tmp_path / "run2.jsonl"
    with jsonlines.open(str(r1), mode="a") as w:
        for l in [1.2, 1.0, 0.9]:
            w.write({"loss": l, "step_time": 0.1, "batch_tokens": 100})
    with jsonlines.open(str(r2), mode="a") as w:
        for l in [1.1, 1.05, 1.0]:
            w.write({"loss": l, "step_time": 0.1, "batch_tokens": 100})
    runs_arg = json.dumps({"exp": str(r1), "base": str(r2)})
    proc = run_cli(["--format", "json", "compare", "summary", "--runs", runs_arg])
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert isinstance(data, list) and len(data) == 2


def test_compare_best_cli(tmp_path: Path):
    r1 = tmp_path / "run1.jsonl"
    r2 = tmp_path / "run2.jsonl"
    with jsonlines.open(str(r1), mode="a") as w:
        for l in [1.2, 1.0, 0.9]:
            w.write({"loss": l})
    with jsonlines.open(str(r2), mode="a") as w:
        for l in [1.1, 1.05, 1.0]:
            w.write({"loss": l})
    runs_arg = json.dumps({"exp": str(r1), "base": str(r2)})
    proc = run_cli(["--format", "json", "compare", "best", "--runs", runs_arg])
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["run_id"] in {"exp", "base"}
