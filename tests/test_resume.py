from __future__ import annotations

import time
from pathlib import Path

from tinker_utils.checkpoint import record
from tinker_utils.resume import latest


def test_latest_strategy(tmp_path: Path):
    p = tmp_path / "ckpts.jsonl"
    record(1, "ckpt/1", {"loss": 1.0}, str(p))
    time.sleep(0.01)
    record(2, "ckpt/2", {"loss": 0.9}, str(p))
    res = latest(str(p), strategy="latest")
    assert res and res["step"] == 2


def test_best_strategy(tmp_path: Path):
    p = tmp_path / "ckpts.jsonl"
    record(1, "ckpt/1", {"loss": 1.0}, str(p))
    record(2, "ckpt/2", {"loss": 0.8}, str(p))
    res = latest(str(p), strategy="best")
    assert res and res["step"] == 2


def test_custom_fn(tmp_path: Path, monkeypatch):
    p = tmp_path / "ckpts.jsonl"
    record(1, "ckpt/1", {"loss": 1.0}, str(p))
    record(2, "ckpt/2", {"loss": 0.8}, str(p))
    mod = tmp_path / "chooser.py"
    mod.write_text(
        """
def pick(checkpoints, meta):
    return checkpoints[0]
""".lstrip()
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    res = latest(str(p), custom_fn="chooser:pick")
    assert res and res["step"] == 1


def test_empty_file(tmp_path: Path):
    p = tmp_path / "ckpts.jsonl"
    assert latest(str(p)) is None
