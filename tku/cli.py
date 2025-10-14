import argparse

try:
    from importlib.metadata import version as pkg_version  # Python 3.8+
except Exception:
    pkg_version = None  # type: ignore


def main() -> None:

    parser = argparse.ArgumentParser(
        prog="tku",
        description=(
            "Tinker Utilities - Decision-making tools for LLM training\n\n"
            "Commands: ckpt, resume, loss, compare, report, batch, config, watch, validate"
        ),
    )
    try:
        v = pkg_version("tinker-utils") if pkg_version else "0.0.0"
    except Exception:
        v = "0.0.0"
    parser.add_argument("--version", action="version", version=f"tku {v}")
    parser.add_argument("--format", choices=["json", "text"], default="json")

    subparsers = parser.add_subparsers(dest="command", required=True)
    # Subcommands will be registered by modules (ckpt, loss, etc.) in later tasks.
    from tku import ckpt as ckpt_cmd
    from tku import loss as loss_cmd
    from tku import config_cmd
    from tku import resume as resume_cmd
    from tku import compare as compare_cmd
    from tku import batch as batch_cmd
    from tku import report as report_cmd
    from tku import validate as validate_cmd
    from tku import watch as watch_cmd

    ckpt_parser = subparsers.add_parser("ckpt", help="Checkpoint management")
    ckpt_cmd.setup_parser(ckpt_parser)
    loss_parser = subparsers.add_parser("loss", help="Training health monitoring")
    loss_cmd.setup_parser(loss_parser)
    config_parser = subparsers.add_parser("config", help="View effective configuration")
    config_cmd.setup_parser(config_parser)
    resume_parser = subparsers.add_parser("resume", help="Find checkpoint to resume from")
    resume_cmd.setup_parser(resume_parser)
    compare_parser = subparsers.add_parser("compare", help="Compare multiple runs")
    compare_cmd.setup_parser(compare_parser)
    batch_parser = subparsers.add_parser("batch", help="Batch statistics")
    batch_cmd.setup_parser(batch_parser)
    report_parser = subparsers.add_parser("report", help="Generate training reports")
    report_cmd.setup_parser(report_parser)
    validate_parser = subparsers.add_parser("validate", help="Validate metrics against rules")
    validate_cmd.setup_parser(validate_parser)
    watch_parser = subparsers.add_parser("watch", help="Monitor metrics in real-time")
    watch_cmd.setup_parser(watch_parser)

    args = parser.parse_args()
    if hasattr(args, "func"):
        return args.func(args)


if __name__ == "__main__":
    main()
