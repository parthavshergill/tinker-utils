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


def test_report_make_cli(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metrics = run_dir / "metrics.jsonl"
    with jsonlines.open(str(metrics), mode="a") as w:
        w.write({"loss": 1.0})
    out_md = str(tmp_path / "REPORT.md")
    out_json = str(tmp_path / "report.json")
    proc = run_cli(
        [
            "--format",
            "json",
            "report",
            "make",
            "--run-dir",
            str(run_dir),
            "--out-md",
            out_md,
            "--out-json",
            out_json,
        ]
    )
    assert proc.returncode == 0
    data = json.loads((tmp_path / "report.json").read_text())
    assert data["run_dir"] == str(run_dir)
