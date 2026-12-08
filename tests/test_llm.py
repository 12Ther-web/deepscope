"""Tests for the LLM client: metering and the budget guard.

litellm is faked, so nothing here makes a network call or costs money.
"""

from __future__ import annotations

import json

import pytest

from deepscope.llm import BudgetExceeded, LLMClient
from deepscope.trace import TraceWriter

MODEL = "deepseek/deepseek-chat"


class FakeUsage:
    prompt_tokens = 1000
    completion_tokens = 200
    prompt_tokens_details = None


class FakeMessage:
    content = "  the answer  "


class FakeChoice:
    message = FakeMessage()


class FakeResponse:
    usage = FakeUsage()
    choices = [FakeChoice()]


def test_completion_is_metered_and_traced(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.completion", lambda **kwargs: FakeResponse())

    with TraceWriter(tmp_path) as trace:
        client = LLMClient(MODEL, trace=trace)
        completion = client.complete("sys", "user", role="planner")

    assert completion.text == "the answer"
    assert completion.prompt_tokens == 1000
    assert completion.completion_tokens == 200
    # 1000*2.0 + 200*8.0 per million
    assert completion.cost_cny == pytest.approx(0.0036)
    assert trace.totals.cost_cny == pytest.approx(0.0036)

    events = [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]
    llm_events = [e for e in events if e["kind"] == "llm_call"]
    assert llm_events[0]["role"] == "planner"
    assert llm_events[0]["model_id"] == MODEL


def test_budget_is_checked_before_calling(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_be_called(**kwargs):
        raise AssertionError("the model must not be called once the budget is spent")

    monkeypatch.setattr("litellm.completion", must_not_be_called)

    with TraceWriter(tmp_path) as trace:
        trace.totals.cost_cny = 5.0
        client = LLMClient(MODEL, trace=trace, max_cost_cny=1.0)
        with pytest.raises(BudgetExceeded):
            client.complete("sys", "user")


def test_no_budget_means_no_guard(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.completion", lambda **kwargs: FakeResponse())
    with TraceWriter(tmp_path) as trace:
        trace.totals.cost_cny = 100.0
        client = LLMClient(MODEL, trace=trace, max_cost_cny=None)
        assert client.complete("s", "u").text == "the answer"


def test_json_mode_sets_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr("litellm.completion", fake_completion)
    LLMClient(MODEL).complete("s", "u", json_mode=True)
    assert seen["response_format"] == {"type": "json_object"}


def test_works_without_a_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.completion", lambda **kwargs: FakeResponse())
    completion = LLMClient(MODEL).complete("s", "u")
    assert completion.cost_cny > 0


def test_empty_model_id_rejected() -> None:
    with pytest.raises(ValueError):
        LLMClient("")
