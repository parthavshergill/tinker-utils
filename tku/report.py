from __future__ import annotations

import argparse

from tku import errors
from tku.fmt import print_result
from tinker_utils.report import make as make_report


def setup_parser(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="report_cmd", required=True)
    p_make = sub.add_parser("make", help="Generate run report")
    p_make.add_argument("--run-dir", required=True)
    p_make.add_argument("--out-md", required=True)
    p_make.add_argument("--out-json", required=True)
    p_make.add_argument("--sections")
    p_make.add_argument("--include")
    p_make.set_defaults(func=run_make)


def run_make(args: argparse.Namespace) -> None:
    sections = args.sections.split(",") if args.sections else None
    include = args.include.split(",") if args.include else None
    res = make_report(args.run_dir, args.out_md, args.out_json, sections=sections, include=include)
    print_result(res, format=args.format, exit_code=errors.EXIT_OK)
