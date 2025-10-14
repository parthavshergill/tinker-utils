import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, List, Dict


def run_cli(
    args: List[str], cwd: Optional[str] = None, env: Optional[Dict] = None
) -> subprocess.CompletedProcess:
    myenv = os.environ.copy()
    if env:
        myenv.update(env)
    return subprocess.run(
        [sys.executable, "-m", "tku.cli", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=myenv,
    )


def test_config_show(tmp_path: Path):
    (tmp_path / "tku.toml").write_text("[ckpt]\nmetric='accuracy'\ncriterion='max'\n")
    proc = run_cli(["--format", "json", "config", "show", "--section", "ckpt"], cwd=str(tmp_path))
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["metric"] == "accuracy" and data["criterion"] == "max"


def test_ckpt_config_precedence(tmp_path: Path, monkeypatch):
    (tmp_path / "tku.toml").write_text("[ckpt]\nmetric='accuracy'\n")
    # Env should override file
    proc = run_cli(
        ["--format", "json", "ckpt", "is-best", "--loss", "1.0", "--ckpts", "ck.jsonl"],
        cwd=str(tmp_path),
        env={"TKU_CKPT_METRIC": "loss"},
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["is_best"] is True
    # CLI should override env
    proc = run_cli(
        [
            "--format",
            "json",
            "ckpt",
            "is-best",
            "--loss",
            "1.0",
            "--ckpts",
            "ck.jsonl",
            "--metric",
            "f1",
            "--criterion",
            "max",
        ],
        cwd=str(tmp_path),
        env={"TKU_CKPT_METRIC": "loss"},
    )
    assert proc.returncode == 0
    # Since custom metric f1 doesn't exist, history empty, still true
    assert json.loads(proc.stdout)["is_best"] is True


def test_loss_config_precedence(tmp_path: Path):
    (tmp_path / "tku.toml").write_text("[loss]\nplateau_window=5\n")
    # With plateau_window=5, a flat short history should NOT plateau yet
    proc = run_cli(
        [
            "--format",
            "json",
            "loss",
            "check",
            "--step",
            "3",
            "--loss",
            "1.0",
            "--history",
            "[1.0,1.0,1.0]",
        ],
        cwd=str(tmp_path),
    )
    assert json.loads(proc.stdout)["is_plateau"] is False

    # Env overrides file (set to 2 → plateau True)
    proc = run_cli(
        [
            "--format",
            "json",
            "loss",
            "check",
            "--step",
            "3",
            "--loss",
            "1.0",
            "--history",
            "[1.0,1.0,1.0]",
        ],
        cwd=str(tmp_path),
        env={"TKU_LOSS_PLATEAU_WINDOW": "2"},
    )
    assert json.loads(proc.stdout)["is_plateau"] is True

    # CLI overrides all
    proc = run_cli(
        [
            "--format",
            "json",
            "loss",
            "check",
            "--step",
            "3",
            "--loss",
            "1.0",
            "--history",
            "[1.0,1.0,1.0]",
            "--plateau-window",
            "1",
        ],
        cwd=str(tmp_path),
    )
    assert json.loads(proc.stdout)["is_plateau"] is True
