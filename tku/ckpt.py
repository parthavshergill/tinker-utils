from __future__ import annotations

import argparse
import json

from tku import errors
from tku.fmt import print_result
from tinker_utils import checkpoint as ckpt_lib
from tinker_utils.state import update_state
import os


def setup_parser(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="ckpt_cmd", required=True)

    p_is_best = sub.add_parser("is-best", help="Decide if this is the best checkpoint")
    p_is_best.add_argument("--loss", type=float, required=True)
    p_is_best.add_argument("--ckpts", required=True, help="Path to checkpoints JSONL")
    p_is_best.add_argument("--metric", default=None)
    p_is_best.add_argument("--criterion", choices=["min", "max"], default=None)
    p_is_best.add_argument("--custom-fn", dest="custom_fn")
    p_is_best.set_defaults(func=run_is_best)

    p_record = sub.add_parser("record", help="Record a checkpoint")
    p_record.add_argument("--step", type=int, required=True)
    p_record.add_argument("--path", required=True)
    p_record.add_argument("--metrics", default="{}", help="JSON string of metrics")
    p_record.add_argument("--ckpts", required=True)
    p_record.set_defaults(func=run_record)

    p_best = sub.add_parser("best", help="Show best checkpoint")
    p_best.add_argument("--ckpts", required=True)
    p_best.add_argument("--metric", default="loss")
    p_best.add_argument("--criterion", choices=["min", "max"], default="min")
    p_best.set_defaults(func=run_best)


def run_is_best(args: argparse.Namespace) -> None:
    # Load config with CLI overrides
    from tku.config import load_config

    cfg = load_config(
        "ckpt",
        {"metric": args.metric, "criterion": args.criterion},
    )
    ok = ckpt_lib.is_best(
        loss=args.loss,
        ckpts_path=args.ckpts,
        metric=cfg.get("metric", "loss"),
        criterion=cfg.get("criterion", "min"),
        custom_fn=args.custom_fn,
    )
    reason = (
        "best by custom function"
        if args.custom_fn
        else f"best by {cfg.get('criterion')} {cfg.get('metric')}"
    )
    print_result({"is_best": ok, "reason": reason}, format=args.format, exit_code=errors.EXIT_OK)


def run_record(args: argparse.Namespace) -> None:
    try:
        metrics = json.loads(args.metrics)
        if not isinstance(metrics, dict):
            raise ValueError("metrics must be a JSON object")
    except Exception as e:
        print_result(
            {"error": f"Invalid metrics: {e}"}, format=args.format, exit_code=errors.EXIT_BAD_INPUT
        )
        return
    ckpt_lib.record(step=args.step, path=args.path, metrics=metrics, ckpts_path=args.ckpts)
    # Auto-update state file with last checkpoint step
    run_dir = os.path.dirname(os.path.abspath(args.ckpts)) or "."
    try:
        update_state(run_dir, {"last_checkpoint_step": args.step})
    except Exception:
        pass
    print_result(
        {"recorded": True, "path": args.path}, format=args.format, exit_code=errors.EXIT_OK
    )


def run_best(args: argparse.Namespace) -> None:
    b = ckpt_lib.best(args.ckpts, metric=args.metric, criterion=args.criterion)
    if b is None:
        print_result({}, format=args.format, exit_code=errors.EXIT_OK)
    else:
        print_result(b, format=args.format, exit_code=errors.EXIT_OK)
