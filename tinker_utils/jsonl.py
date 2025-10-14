from __future__ import annotations

import json
import os
import sys
from collections import deque
from typing import Iterator, Dict, Any, List

import jsonlines


def append(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with jsonlines.open(path, mode="a") as writer:
        writer.write(obj)


def iter_records(path: str) -> Iterator[Dict]:
    # Delegate to tolerant iterator to avoid breaking on truncated lines
    for obj in safe_iter(path):
        yield obj


def read_all(path: str) -> List[Dict]:
    return list(iter_records(path))


def tail(path: str, n: int) -> List[Dict]:
    if n <= 0:
        return []
    dq: deque = deque(maxlen=n)
    for rec in iter_records(path):
        dq.append(rec)
    return list(dq)


def safe_iter(path: str, warn: bool = True) -> Iterator[Dict[str, Any]]:
    """Iterate JSONL, skipping malformed lines with optional stderr warnings.

    Uses json.loads on raw lines to allow per-line error handling.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception as e:
                    if warn:
                        sys.stderr.write(f"Warning: Malformed JSON at {path}:{i}: {e} — skipped\n")
                    continue
                if isinstance(obj, dict):
                    yield obj
    except FileNotFoundError:
        return
