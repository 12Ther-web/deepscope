"""Command-line entry point for deepscope (M0 skeleton)."""

from __future__ import annotations

import argparse

from deepscope import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser.

    Kept separate from :func:`main` so tests can assert on the interface
    without executing the pipeline.
    """
    parser = argparse.ArgumentParser(
        prog="deepscope",
        description="Deep research agent with citation verification, built on smolagents.",
    )
    parser.add_argument("question", nargs="?", help="the research question to investigate")
    parser.add_argument(
        "--version",
        action="version",
        version=f"deepscope {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.question:
        parser.print_help()
        return 2

    # M0: only the interface exists. The pipeline (planner -> researcher ->
    # synthesizer -> verifier) lands in v0.1.
    print("[deepscope] pipeline not wired up yet (v0.1 milestone)")
    print(f"[deepscope] question: {args.question}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
