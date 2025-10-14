import argparse
import json

from tku import errors
from tku.fmt import print_result
from tinker_utils.compare import best_run as best_run_lib
from tinker_utils.compare import summary as summary_lib
from typing import Dict


def setup_parser(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="compare_cmd", required=True)

    p_sum = sub.add_parser("summary", help="Summarize multiple runs")
    p_sum.add_argument("--runs", required=True, help="JSON mapping of run_id to metrics.jsonl path")
    p_sum.add_argument("--metric", default=None)
    p_sum.add_argument("--mode", choices=["min", "max"], default=None)
    p_sum.add_argument("--custom-fn", dest="custom_fn")
    p_sum.set_defaults(func=run_summary)

    p_best = sub.add_parser("best", help="Pick the best run")
    p_best.add_argument("--runs", required=True)
    p_best.add_argument("--metric", default=None)
    p_best.add_argument("--mode", choices=["min", "max"], default=None)
    p_best.set_defaults(func=run_best)


def _parse_runs(s: str) -> Dict[str, str]:
    data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError("--runs must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def run_summary(args: argparse.Namespace) -> None:
    try:
        run_files = _parse_runs(args.runs)
    except Exception as e:
        print_result(
            {"error": f"Invalid runs: {e}"}, format=args.format, exit_code=errors.EXIT_BAD_INPUT
        )
        return
    # Load config with precedence: file/env → CLI
    from tku.config import load_config

    cfg = load_config("compare", {"metric": args.metric, "mode": args.mode})
    res = summary_lib(
        run_files,
        metric=cfg.get("metric", "loss"),
        mode=cfg.get("mode", "min"),
        custom_fn=args.custom_fn,
    )
    print_result(res, format=args.format, exit_code=errors.EXIT_OK)


def run_best(args: argparse.Namespace) -> None:
    try:
        run_files = _parse_runs(args.runs)
    except Exception as e:
        print_result(
            {"error": f"Invalid runs: {e}"}, format=args.format, exit_code=errors.EXIT_BAD_INPUT
        )
        return
    from tku.config import load_config

    cfg = load_config("compare", {"metric": args.metric, "mode": args.mode})
    res = best_run_lib(run_files, metric=cfg.get("metric", "loss"), mode=cfg.get("mode", "min"))
    print_result(res, format=args.format, exit_code=errors.EXIT_OK)
