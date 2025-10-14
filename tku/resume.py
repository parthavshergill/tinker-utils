from __future__ import annotations

import argparse

from tku import errors
from tku.fmt import print_result
from tinker_utils.resume import latest as resume_latest


def setup_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ckpts", required=True)
    parser.add_argument("--strategy", choices=["latest", "best"], default=None)
    parser.add_argument("--custom-fn", dest="custom_fn")
    parser.set_defaults(func=run_resume)


def run_resume(args: argparse.Namespace) -> None:
    # Load config with precedence
    from tku.config import load_config

    cfg = load_config("resume", {"strategy": args.strategy})
    res = resume_latest(
        args.ckpts, strategy=cfg.get("strategy", "latest"), custom_fn=args.custom_fn
    )
    if not res:
        print_result({}, format=args.format, exit_code=errors.EXIT_NOT_FOUND)
    else:
        print_result(res, format=args.format, exit_code=errors.EXIT_OK)
