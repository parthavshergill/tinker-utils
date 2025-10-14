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


def test_validate_rules(tmp_path: Path):
    metrics = tmp_path / "metrics.jsonl"
    with jsonlines.open(str(metrics), mode="a") as w:
        for l in [1.0, 1.1, 0.95, 0.96]:
            w.write({"loss": l})
    rules = tmp_path / "rules.toml"
    rules.write_text(
        """
[rules]
max_loss = 2.0
min_accuracy = 0.5
allow_nan = false
max_steps_no_improve = 10
""".strip()
    )
    proc = run_cli(
        ["--format", "json", "validate", "metrics", "--path", str(metrics), "--rules", str(rules)]
    )
    assert proc.returncode == 0

    # Violation: set max_loss very small
    rules.write_text(
        """
[rules]
max_loss = 0.5
""".strip()
    )
    proc = run_cli(
        ["--format", "json", "validate", "metrics", "--path", str(metrics), "--rules", str(rules)]
    )
    assert proc.returncode == 2
