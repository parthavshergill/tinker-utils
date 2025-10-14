from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from typing import Optional


def load_callable(dotted: Optional[str], fallback: Callable) -> Callable:
    """
    Load 'pkg.mod:func'. On error, print warning to stderr and return fallback.
    Never raise exceptions.
    """
    if dotted is None:
        return fallback
    try:
        module_path, func_name = dotted.rsplit(":", 1)
        module = importlib.import_module(module_path)
        return getattr(module, func_name)
    except Exception as e:  # noqa: BLE001 - soft-fail with warning
        print(f"Warning: Failed to load '{dotted}': {e}", file=sys.stderr)
        return fallback
