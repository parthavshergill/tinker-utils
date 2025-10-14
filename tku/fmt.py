from __future__ import annotations

import json
import sys


def format_output(data: dict, format: str = "json") -> str:
    """
    json: JSON to stdout
    text: "OK: {key}={val} ..." or "ERR: {message}"
    """
    if format == "json":
        return json.dumps(data)
    if format == "text":
        if "error" in data or "message" in data and data.get("ok") is False:
            msg = data.get("error") or data.get("message")
            return f"ERR: {msg}"
        parts = [f"{k}={data[k]}" for k in sorted(data.keys())]
        return "OK: " + ", ".join(parts)
    raise ValueError(f"Unknown format: {format}")


def print_result(data: dict, format: str = "json", exit_code: int = 0) -> None:
    """Print formatted output and exit."""
    text = format_output(data, format)
    print(text)
    sys.exit(exit_code)
