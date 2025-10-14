import json
import subprocess
import sys
from typing import List
from pathlib import Path


def run_cli(args: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tku.cli", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_is_best_cli(tmp_path: Path):
    ck = tmp_path / "ckpts.jsonl"
    proc = run_cli(["--format", "json", "ckpt", "is-best", "--loss", "0.5", "--ckpts", str(ck)])
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["is_best"] is True


def test_record_cli(tmp_path: Path):
    ck = tmp_path / "ckpts.jsonl"
    proc = run_cli(
        [
            "--format",
            "json",
            "ckpt",
            "record",
            "--step",
            "10",
            "--path",
            "ckpt/10",
            "--metrics",
            '{"loss":0.9}',
            "--ckpts",
            str(ck),
        ]
    )
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data == {"recorded": True, "path": "ckpt/10"}


def test_best_cli(tmp_path: Path):
    ck = tmp_path / "ckpts.jsonl"
    run_cli(
        [
            "ckpt",
            "record",
            "--step",
            "1",
            "--path",
            "ckpt/1",
            "--metrics",
            '{"loss":1.2}',
            "--ckpts",
            str(ck),
        ]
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
            '{"loss":0.8}',
            "--ckpts",
            str(ck),
        ]
    )
    run_cli(
        [
            "ckpt",
            "record",
            "--step",
            "3",
            "--path",
            "ckpt/3",
            "--metrics",
            '{"loss":0.9}',
            "--ckpts",
            str(ck),
        ]
    )

    proc = run_cli(["--format", "json", "ckpt", "best", "--ckpts", str(ck)])
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["step"] == 2 and data["path"] == "ckpt/2"
