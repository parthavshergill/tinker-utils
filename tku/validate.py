import argparse
import math

from tku import errors
from tku.fmt import print_result
from tinker_utils.jsonl import safe_iter
from typing import List

try:
    import tomllib as toml
except ModuleNotFoundError:  # pragma: no cover
    import tomli as toml  # type: ignore


def setup_parser(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="validate_cmd", required=True)
    p = sub.add_parser("metrics", help="Validate metrics against rules")
    p.add_argument("--path", required=True)
    p.add_argument("--rules", required=True)
    p.set_defaults(func=run_metrics)


def run_metrics(args: argparse.Namespace) -> None:
    with open(args.rules, "rb") as f:
        cfg = toml.load(f)
    rules = cfg.get("rules", {}) if isinstance(cfg, dict) else {}
    violations: List[str] = []

    history = list(safe_iter(args.path))
    losses = [x.get("loss") for x in history if isinstance(x.get("loss"), (int, float))]
    accs = [x.get("accuracy") for x in history if isinstance(x.get("accuracy"), (int, float))]

    max_loss = rules.get("max_loss")
    if max_loss is not None and any(val is not None and val > max_loss for val in losses):
        violations.append(f"loss exceeded max_loss {max_loss}")

    min_acc = rules.get("min_accuracy")
    if min_acc is not None and any(a is not None and a < min_acc for a in accs):
        violations.append(f"accuracy below min_accuracy {min_acc}")

    allow_nan = rules.get("allow_nan", True)
    if not allow_nan:
        for rec in history:
            for v in rec.values():
                if isinstance(v, float) and math.isnan(v):
                    violations.append("NaN detected")
                    break

    # Steps without improvement in loss
    max_no_improve = rules.get("max_steps_no_improve")
    if max_no_improve is not None and losses:
        best_so_far = float("inf")
        last_improve_idx = -1
        for idx, val in enumerate(losses):
            if val <= best_so_far - 1e-12:
                best_so_far = val
                last_improve_idx = idx
        steps_no_improve = len(losses) - 1 - last_improve_idx
        if steps_no_improve > max_no_improve:
            violations.append("too many steps without improvement")

    if violations:
        print_result(
            {"ok": False, "message": "; ".join(violations)},
            format=args.format,
            exit_code=errors.EXIT_BAD_INPUT,
        )
    else:
        print_result({"ok": True}, format=args.format, exit_code=errors.EXIT_OK)
