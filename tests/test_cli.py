"""Tests for the CLI surface (M0).

These assert the interface only — no network, no API key, no cost.
"""

from __future__ import annotations

import pytest

from deepscope import __version__
from deepscope.cli import build_parser, main


def test_version_flag_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_question_prints_help_and_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "research question" in capsys.readouterr().out


def test_question_is_echoed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["smolagents vs LangGraph"]) == 0
    assert "smolagents vs LangGraph" in capsys.readouterr().out


def test_parser_accepts_positional_question() -> None:
    args = build_parser().parse_args(["what is MCP?"])
    assert args.question == "what is MCP?"
