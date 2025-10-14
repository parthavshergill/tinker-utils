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


def test_end_to_end(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metrics = run_dir / "metrics.jsonl"
    ckpts = run_dir / "checkpoints.jsonl"

    # Write some metrics
    with jsonlines.open(str(metrics), mode="a") as w:
        w.write({"step": 1, "loss": 1.2})
        w.write({"step": 2, "loss": 0.9})

    # Record a checkpoint via CLI
    proc = run_cli(
        [
            "ckpt",
            "record",
            "--step",
            "2",
            "--path",
            "ckpt/2",
            "--metrics",
            '{"loss":0.9}',
            "--ckpts",
            str(ckpts),
        ],
        cwd=str(run_dir),
    )
    assert proc.returncode == 0

    # Check best via CLI
    proc = run_cli(["--format", "json", "ckpt", "best", "--ckpts", str(ckpts)])
    assert proc.returncode == 0 and json.loads(proc.stdout)["step"] == 2

    # Loss health check
    proc = run_cli(
        [
            "--format",
            "json",
            "loss",
            "check",
            "--step",
            "3",
            "--loss",
            "0.85",
            "--history",
            "[1.2,0.9]",
        ]
    )
    assert proc.returncode == 0

    # Compare using one run
    runs = json.dumps({"run": str(metrics)})
    proc = run_cli(["--format", "json", "compare", "summary", "--runs", runs])
    assert proc.returncode == 0
