"""Tests for the CLI surface.

These assert the interface and the failure paths only. The happy path is
exercised by tests/test_pipeline.py with the pipeline stubbed out, so no test
here touches the network or costs money.
"""

from __future__ import annotations

import pytest

from deepscope import __version__
from deepscope.cli import build_parser, main

ALL_KEYS = ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY")


def test_version_flag_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_question_prints_help_and_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "research question" in capsys.readouterr().out


def test_parser_accepts_positional_question() -> None:
    args = build_parser().parse_args(["what is MCP?"])
    assert args.question == "what is MCP?"


def test_parser_accepts_model_and_out() -> None:
    args = build_parser().parse_args(["q", "--model", "dashscope/qwen-plus", "--out", "r.md"])
    assert args.model == "dashscope/qwen-plus"
    assert args.out == "r.md"


def test_quiet_flag() -> None:
    assert build_parser().parse_args(["q", "-q"]).quiet is True
    assert build_parser().parse_args(["q"]).quiet is False


def test_missing_credential_is_a_clean_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in ALL_KEYS:
        monkeypatch.delenv(key, raising=False)

    assert main(["anything at all"]) == 1
    captured = capsys.readouterr()
    assert "ERROR" in captured.err
    assert "no credential" in captured.err
