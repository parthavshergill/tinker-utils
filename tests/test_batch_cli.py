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


def test_batch_stats_cli():
    proc = run_cli(["--format", "json", "batch", "stats", "--token-lengths", "[128,512,256]"])
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["batch_tokens"] == 896
