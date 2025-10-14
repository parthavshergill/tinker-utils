from __future__ import annotations

import os
from pathlib import Path

import builtins

from tku.config import DEFAULTS, get_effective_config, load_config


def test_defaults_only(monkeypatch):
    # Ensure no env and no files are used
    for k in list(os.environ.keys()):
        if k.startswith("TKU_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(Path.cwd())
    cfg = get_effective_config("ckpt")
    assert cfg == DEFAULTS["ckpt"]


def test_toml_override(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tku.toml").write_text(
        """
[ckpt]
metric = "accuracy"
criterion = "max"
""".strip()
    )
    cfg = load_config("ckpt")
    assert cfg["metric"] == "accuracy"
    assert cfg["criterion"] == "max"


def test_env_override(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TKU_CKPT_METRIC", "accuracy")
    cfg = load_config("ckpt")
    assert cfg["metric"] == "accuracy"


def test_cli_override(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tku.toml").write_text(
        """
[ckpt]
metric = "accuracy"
criterion = "max"
""".strip()
    )
    monkeypatch.setenv("TKU_CKPT_METRIC", "loss")
    cfg = load_config("ckpt", {"metric": "f1"})
    assert cfg["metric"] == "f1"


def test_xdg_search(tmp_path: Path, monkeypatch):
    # Setup home and XDG paths
    xdg = tmp_path / "xdg"
    home = tmp_path / "home"
    (xdg / "tku").mkdir(parents=True)
    (home / ".config" / "tku").mkdir(parents=True)
    (xdg / "tku" / "tku.toml").write_text("[ckpt]\nmetric='xdg'\n")
    (home / ".config" / "tku" / "tku.toml").write_text("[ckpt]\nmetric='home'\n")

    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setenv("HOME", str(home))

    # 1) No local file → XDG used
    monkeypatch.chdir(tmp_path)
    cfg = load_config("ckpt")
    assert cfg["metric"] == "xdg"

    # 2) Local file overrides XDG
    (tmp_path / "tku.toml").write_text("[ckpt]\nmetric='local'\n")
    cfg = load_config("ckpt")
    assert cfg["metric"] == "local"
