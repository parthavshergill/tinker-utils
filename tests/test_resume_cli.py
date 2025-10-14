import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, List


def run_cli(args: List[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tku.cli", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
    )


def test_resume_latest_cli(tmp_path: Path):
    ck = tmp_path / "ckpts.jsonl"
    # No checkpoints → exit 3
    proc = run_cli(["--format", "json", "resume", "--ckpts", str(ck), "--strategy", "latest"])
    assert proc.returncode == 3

    # Create some checkpoints via ckpt CLI
    run_cli(
        [
            "ckpt",
            "record",
            "--step",
            "1",
            "--path",
            "ckpt/1",
            "--metrics",
            '{"loss":1.0}',
            "--ckpts",
            str(ck),
        ],
        cwd=str(tmp_path),
    )
    run_cli(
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
            str(ck),
        ],
        cwd=str(tmp_path),
    )

    proc = run_cli(["--format", "json", "resume", "--ckpts", str(ck), "--strategy", "latest"])
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["step"] == 2
