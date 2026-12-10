"""Command-line interface for Ba-Lipi."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from balipi import __version__


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``balipi`` CLI."""
    parser = argparse.ArgumentParser(
        prog="balipi",
        description="Ba-Lipi: A Roman Sindhi benchmark for language models.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser(
        "run",
        help="Run the benchmark on a Hugging Face model.",
    )
    run_parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model identifier.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``balipi`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        print("not implemented yet")
        return 2
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

