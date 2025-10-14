from __future__ import annotations

import json
import os
from pathlib import Path

from tinker_utils.state import get_state, update_state


def test_create_state(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    update_state(str(run_dir), {"run_id": "exp-001"})
    state = get_state(str(run_dir))
    assert state["run_id"] == "exp-001"
    assert (run_dir / ".tku" / "state.json").is_file()


def test_merge_updates(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    update_state(str(run_dir), {"a": 1, "b": 2})
    update_state(str(run_dir), {"b": 3, "c": 4})
    state = get_state(str(run_dir))
    assert state["a"] == 1 and state["b"] == 3 and state["c"] == 4


def test_atomic_write(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    update_state(str(run_dir), {"x": 1})
    path = run_dir / ".tku" / "state.json"
    assert path.is_file()
    # Ensure no temp files remain
    leftovers = list((run_dir / ".tku").glob("state.json.tmp"))
    assert leftovers == []
    # Valid JSON content
    data = json.loads(path.read_text())
    assert isinstance(data, dict) and data.get("x") == 1
