from __future__ import annotations

import argparse

from tku import errors
from tku.fmt import print_result
from tku.config import get_effective_config


def setup_parser(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="config_cmd", required=True)
    p_show = sub.add_parser("show", help="Show effective configuration for a section")
    p_show.add_argument("--section", required=True)
    p_show.set_defaults(func=run_show)


def run_show(args: argparse.Namespace) -> None:
    cfg = get_effective_config(args.section)
    print_result(cfg, format=args.format, exit_code=errors.EXIT_OK)
