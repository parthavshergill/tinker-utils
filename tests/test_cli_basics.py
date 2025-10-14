from __future__ import annotations

import json
import subprocess
import sys

from tku import errors
from tku.fmt import format_output


def test_help_message():
    # Use module invocation to avoid PATH issues
    proc = subprocess.run(
        [sys.executable, "-m", "tku.cli", "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode == 0
    assert "usage:" in proc.stdout


def test_format_json():
    out = format_output({"is_best": True}, "json")
    assert json.loads(out) == {"is_best": True}


def test_format_text():
    out = format_output({"is_best": True}, "text")
    assert out.startswith("OK:")
    assert "is_best=True" in out


def test_exit_codes():
    codes = {errors.EXIT_OK, errors.EXIT_BAD_INPUT, errors.EXIT_NOT_FOUND, errors.EXIT_IO_ERROR}
    assert len(codes) == 4  # all distinct
