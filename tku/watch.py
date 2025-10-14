from __future__ import annotations

import argparse
import os
import time

from tku import errors
from tku.fmt import print_result
from tinker_utils.jsonl import safe_iter


def setup_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--path", required=True)
    parser.add_argument("--metrics", default=None, help="Comma-separated metric names")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--wait-for-change", action="store_true")
    parser.add_argument("--timeout", type=float, default=0.0)
    parser.set_defaults(func=run_watch)


def run_watch(args: argparse.Namespace) -> None:
    metrics = [m.strip() for m in args.metrics.split(",")] if args.metrics else None
    if args.wait_for_change:
        start = time.time()
        last_mtime = os.path.getmtime(args.path) if os.path.exists(args.path) else None
        while True:
            time.sleep(min(args.interval, 0.1))
            current_mtime = os.path.getmtime(args.path) if os.path.exists(args.path) else None
            if current_mtime and current_mtime != last_mtime:
                break
            if args.timeout and (time.time() - start) >= args.timeout:
                print_result(
                    {"changed": False, "timeout": True},
                    format=args.format,
                    exit_code=errors.EXIT_OK,
                )
                return
        print_result({"changed": True}, format=args.format, exit_code=errors.EXIT_OK)
        return

    # Poll once for tests; print last valid line (tolerate malformed tail lines)
    items = list(safe_iter(args.path))
    if not items:
        print_result({}, format=args.format, exit_code=errors.EXIT_OK)
        return
    last = items[-1]
    out = {k: last.get(k) for k in metrics} if metrics else last
    print_result(out, format=args.format, exit_code=errors.EXIT_OK)
