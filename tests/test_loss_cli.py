import json
import subprocess
import sys
from typing import List


def run_cli(args: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tku.cli", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_loss_check_cli():
    proc = run_cli(
        [
            "--format",
            "json",
            "loss",
            "check",
            "--step",
            "10",
            "--loss",
            "3.0",
            "--history",
            "[1.0,1.1,1.0,0.95,1.0,1.05,1.0,0.98,1.0,1.02]",
        ]
    )
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert set(["is_spike", "is_plateau", "steps_no_improve", "prev_loss", "best_loss"]).issubset(
        data.keys()
    )
