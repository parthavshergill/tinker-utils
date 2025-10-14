from __future__ import annotations

import os
import pathlib
from typing import Any, Dict, Optional

try:  # Python 3.11+
    import tomllib as toml
except ModuleNotFoundError:  # pragma: no cover - exercised on <3.11
    import tomli as toml  # type: ignore


DEFAULTS: Dict[str, Dict[str, Any]] = {
    "ckpt": {"metric": "loss", "criterion": "min"},
    "resume": {"strategy": "latest"},
    "loss": {"spike_threshold": 2.0, "plateau_eps": 1e-3, "plateau_window": 50},
    "compare": {"metric": "loss", "mode": "min"},
}


def _find_config_file() -> Optional[pathlib.Path]:
    candidates: list[pathlib.Path] = []
    cwd = pathlib.Path.cwd() / "tku.toml"
    candidates.append(cwd)

    xdg_home = os.environ.get("XDG_CONFIG_HOME")
    if xdg_home:
        candidates.append(pathlib.Path(xdg_home) / "tku" / "tku.toml")
    else:
        candidates.append(pathlib.Path.home() / ".config" / "tku" / "tku.toml")

    for p in candidates:
        if p.is_file():
            return p
    return None


def _load_toml(path: Optional[pathlib.Path]) -> Dict:
    if not path:
        return {}
    try:
        with path.open("rb") as f:
            return toml.load(f) or {}
    except Exception:
        return {}


def _apply_env(section: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(cfg)
    prefix = f"TKU_{section.upper()}_"
    for key, val in os.environ.items():
        if not key.startswith(prefix):
            continue
        sub = key[len(prefix) :]
        if not sub:
            continue
        out[sub.lower()] = _coerce_env_value(val)
    return out


def _coerce_env_value(val: str) -> Any:
    lower = val.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def load_config(section: str, cli_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Load config for [section] with precedence:
    CLI overrides → TKU_* env vars → tku.toml → builtin defaults

    Search paths: ./tku.toml, $XDG_CONFIG_HOME/tku/tku.toml, ~/.config/tku/tku.toml
    """
    base: Dict[str, Any] = dict(DEFAULTS.get(section, {}))

    data = _load_toml(_find_config_file())
    if isinstance(data, dict) and section in data and isinstance(data[section], dict):
        base.update(data[section])

    base = _apply_env(section, base)

    if cli_overrides:
        # Only apply known keys and non-None values
        for k, v in cli_overrides.items():
            if v is None:
                continue
            if k in base:
                base[k] = v

    return base


def get_effective_config(section: str) -> Dict[str, Any]:
    """Return resolved config for debugging (no CLI overrides)."""
    return load_config(section, None)
