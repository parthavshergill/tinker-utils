from __future__ import annotations

import argparse
import json

from tku import errors
from tku.fmt import print_result
from tinker_utils import loss as loss_lib
from tinker_utils.state import update_state
import os


def setup_parser(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="loss_cmd", required=True)

    p_check = sub.add_parser("check", help="Check training loss health")
    p_check.add_argument("--step", type=int, required=True)
    p_check.add_argument("--loss", type=float, required=True)
    p_check.add_argument("--history", default="[]", help="JSON array of recent losses")
    p_check.add_argument("--spike-threshold", type=float, default=None)
    p_check.add_argument("--plateau-eps", type=float, default=None)
    p_check.add_argument("--plateau-window", type=int, default=None)
    p_check.set_defaults(func=run_check)


def run_check(args: argparse.Namespace) -> None:
    try:
        history = json.loads(args.history)
        if not isinstance(history, list):
            raise ValueError("history must be a JSON array")
    except Exception as e:
        print_result(
            {"error": f"Invalid history: {e}"}, format=args.format, exit_code=errors.EXIT_BAD_INPUT
        )
        return
    # Load config with CLI overrides
    from tku.config import load_config

    cfg = load_config(
        "loss",
        {
            "spike_threshold": args.spike_threshold,
            "plateau_eps": args.plateau_eps,
            "plateau_window": args.plateau_window,
        },
    )
    res = loss_lib.check(
        step=args.step,
        loss=args.loss,
        history=history,
        spike_threshold=cfg.get("spike_threshold", 2.0),
        plateau_eps=cfg.get("plateau_eps", 1e-3),
        plateau_window=int(cfg.get("plateau_window", 50)),
    )
    # Auto-update state with basic health status.
    # If user provided a run dir via env TKU_RUN_DIR, use it; else no-op.
    run_dir = os.environ.get("TKU_RUN_DIR")
    if run_dir:
        try:
            status = "healthy" if not res.get("is_spike") and not res.get("is_plateau") else "issue"
            update_state(run_dir, {"status": status})
        except Exception:
            pass
    print_result(res, format=args.format, exit_code=errors.EXIT_OK)
