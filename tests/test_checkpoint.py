from __future__ import annotations

from pathlib import Path

from tinker_utils.checkpoint import best, is_best, record
import jsonlines


def test_is_best_first(tmp_path: Path) -> None:
    p = tmp_path / "ckpts.jsonl"
    assert is_best(1.0, str(p)) is True


def test_is_best_min(tmp_path: Path) -> None:
    p = tmp_path / "ckpts.jsonl"
    record(1, "ckpt/1", {"loss": 1.0}, str(p))
    record(2, "ckpt/2", {"loss": 0.9}, str(p))
    assert is_best(0.95, str(p), metric="loss", criterion="min") is False
    assert is_best(0.85, str(p), metric="loss", criterion="min") is True


def test_is_best_max(tmp_path: Path) -> None:
    p = tmp_path / "ckpts.jsonl"
    record(1, "ckpt/1", {"acc": 0.8}, str(p))
    record(2, "ckpt/2", {"acc": 0.85}, str(p))
    assert is_best(0.84, str(p), metric="acc", criterion="max") is False
    assert is_best(0.90, str(p), metric="acc", criterion="max") is True


def test_is_best_custom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pytest  # type: ignore  # for type hints only

    p = tmp_path / "ckpts.jsonl"
    mod = tmp_path / "custom_mod.py"
    mod.write_text(
        """
def pick(value, history, meta):
    return value < 0.5
""".lstrip()
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert is_best(0.4, str(p), custom_fn="custom_mod:pick") is True
    assert is_best(0.6, str(p), custom_fn="custom_mod:pick") is False


def test_record(tmp_path: Path) -> None:
    p = tmp_path / "ckpts.jsonl"
    record(10, "ckpt/10", {"loss": 0.99}, str(p))
    with jsonlines.open(str(p)) as r:
        items = list(r)
    assert len(items) == 1
    it = items[0]
    assert it["step"] == 10 and it["path"] == "ckpt/10" and it["loss"] == 0.99
    assert "timestamp" in it


def test_best(tmp_path: Path) -> None:
    p = tmp_path / "ckpts.jsonl"
    record(1, "ckpt/1", {"loss": 1.2}, str(p))
    record(2, "ckpt/2", {"loss": 0.8}, str(p))
    record(3, "ckpt/3", {"loss": 0.9}, str(p))
    b = best(str(p))
    assert b is not None
    assert b["step"] == 2 and b["path"] == "ckpt/2"
