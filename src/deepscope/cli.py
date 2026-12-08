"""Command-line entry point for deepscope."""

from __future__ import annotations

import argparse
import sys
import time

from deepscope import __version__


def _force_utf8_console() -> None:
    """Make stdout/stderr survive emoji and non-ASCII report text.

    A Windows console defaults to a legacy code page (GBK on Chinese systems),
    which raises UnicodeEncodeError on characters like emoji. Reports and search
    snippets contain plenty of those, so reconfigure to UTF-8 with replacement
    rather than letting a finished report die on its last print.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # pragma: no cover - non-reconfigurable
            pass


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
        "--model",
        default=None,
        help="model id to use, e.g. deepseek/deepseek-chat (overrides DEFAULT_MODEL)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="also write the Markdown report to this path",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress progress lines on stderr",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"deepscope {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code."""
    _force_utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.question:
        parser.print_help()
        return 2

    # Imported lazily so --help and --version stay fast and dependency-free.
    from deepscope.config import Settings
    from deepscope.pipeline import MissingCredentialError, run

    settings = Settings.from_env()

    started = time.perf_counter()

    def progress(message: str) -> None:
        # flushed on purpose: a run takes minutes, and silence is
        # indistinguishable from a hang.
        print(f"[{time.perf_counter() - started:6.1f}s] {message}", file=sys.stderr, flush=True)

    try:
        output = run(
            args.question,
            settings=settings,
            model_id=args.model,
            progress=None if args.quiet else progress,
        )
    except MissingCredentialError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Hint: put the key in the dotenv file next to pyproject.toml.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("\ninterrupted", file=sys.stderr)
        return 130

    print(output.report.markdown)

    if args.out:
        from pathlib import Path

        Path(args.out).write_text(output.report.markdown + "\n", encoding="utf-8")

    summary = [
        "",
        "---",
        f"run:       {output.run_id}",
        f"artifacts: {output.run_dir}",
        f"sources:   {output.evidence_count} read, "
        f"{len(output.report.citations_used)} cited, "
        f"{len(output.report.removed_citations)} dangling citations removed",
        f"cost:      {output.cost_cny:.4f} CNY",
        f"latency:   {output.latency_s:.1f}s",
    ]
    print("\n".join(summary), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
