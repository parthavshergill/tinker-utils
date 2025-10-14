import json
import subprocess
import sys
import time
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


def test_watch_polling(tmp_path: Path):
    p = tmp_path / "metrics.jsonl"
    with jsonlines.open(str(p), mode="a") as w:
        w.write({"step": 1, "loss": 1.0, "accuracy": 0.5})
        w.write({"step": 2, "loss": 0.9, "accuracy": 0.6})
    proc = run_cli(["--format", "json", "watch", "--path", str(p), "--metrics", "step,loss"])
    data = json.loads(proc.stdout)
    assert data == {"step": 2, "loss": 0.9}


def test_watch_timeout(tmp_path: Path):
    p = tmp_path / "metrics.jsonl"
    proc = run_cli(
        [
            "--format",
            "json",
            "watch",
            "--path",
            str(p),
            "--wait-for-change",
            "--timeout",
            "0.2",
            "--interval",
            "0.05",
        ]
    )
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["timeout"] is True and data["changed"] is False


def test_watch_skips_malformed(tmp_path: Path):
    p = tmp_path / "metrics.jsonl"
    p.write_text("{" + '"step"' + ":1}\n{" + '"step"' + ":2}\n{" + '"step"' + ":broken\n")
    proc = run_cli(["--format", "json", "watch", "--path", str(p), "--metrics", "step"])
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data == {"step": 2}
