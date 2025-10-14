from __future__ import annotations

import json
import os
from datetime import datetime, timezone
import tempfile


def _state_path(run_dir: str) -> str:
    return os.path.join(run_dir, ".tku", "state.json")


def update_state(run_dir: str, updates: dict) -> None:
    """
    Update .tku/state.json atomically.
    Creates file if missing. Merges updates into existing state.
    """
    path = _state_path(run_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "r", encoding="utf-8") as f:
            current = json.load(f)
            if not isinstance(current, dict):
                current = {}
    except FileNotFoundError:
        current = {}
    except Exception:
        current = {}

    current.update(updates or {})
    # Always refresh timestamp to reflect this write
    current["last_updated"] = datetime.now(timezone.utc).isoformat()

    dirpath = os.path.dirname(path) or "."
    os.makedirs(dirpath, exist_ok=True)
    tmp_file = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dirpath, delete=False) as f:
            tmp_file = f.name
            json.dump(current, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, path)
    finally:
        if tmp_file and os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except Exception:
                pass


def get_state(run_dir: str) -> dict:
    """
    Read .tku/state.json, return dict. Returns empty dict if missing.
    """
    path = _state_path(run_dir)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception:
        return {}
