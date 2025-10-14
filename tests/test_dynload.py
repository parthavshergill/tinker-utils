from __future__ import annotations

import sys
from pathlib import Path

from tinker_utils.dynload import load_callable


def test_valid_path(tmp_path: Path, monkeypatch):
    mod = tmp_path / "mymod.py"
    mod.write_text(
        """
def is_best_fn(value, history, meta):
    return value < 1.0
""".lstrip()
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    fn = load_callable("mymod:is_best_fn", fallback=lambda *a, **k: False)
    assert fn(0.5, [], {}) is True


def test_invalid_path(capsys):
    fb = lambda *a, **k: "fallback"  # noqa: E731
    fn = load_callable("nope.mod:func", fallback=fb)
    assert fn(1, 2, 3) == "fallback"
    captured = capsys.readouterr()
    assert "Warning: Failed to load" in captured.err


def test_none_path(capsys):
    fb = lambda *a, **k: 123  # noqa: E731
    fn = load_callable(None, fallback=fb)
    assert fn() == 123
    captured = capsys.readouterr()
    # No warning when dotted is None
    assert captured.err == ""
