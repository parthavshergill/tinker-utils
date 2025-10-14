from __future__ import annotations

import argparse
import json

from tku import errors
from tku.fmt import print_result
from tinker_utils.batch import padding_stats


def setup_parser(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="batch_cmd", required=True)
    p_stats = sub.add_parser("stats", help="Compute batch padding statistics")
    p_stats.add_argument("--token-lengths", required=True, help="JSON array of token lengths")
    p_stats.set_defaults(func=run_stats)


def run_stats(args: argparse.Namespace) -> None:
    try:
        arr = json.loads(args.token_lengths)
        if not isinstance(arr, list):
            raise ValueError("--token-lengths must be a JSON array")
        arr = [int(x) for x in arr]
    except Exception as e:
        print_result(
            {"error": f"Invalid token lengths: {e}"},
            format=args.format,
            exit_code=errors.EXIT_BAD_INPUT,
        )
        return
    res = padding_stats(arr)
    print_result(res, format=args.format, exit_code=errors.EXIT_OK)
