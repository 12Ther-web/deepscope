"""Tests for planning: schema validation, the retry, and the fallback.

The model is faked, so these run offline and cost nothing.
"""

from __future__ import annotations

import json

import pytest

from deepscope.llm import Completion
from deepscope.planner import (
    Plan,
    PlanningError,
    fallback_plan,
    make_plan,
    parse_plan,
)

QUESTION = "smolagents 和 LangGraph 的核心区别是什么？"


class FakeLLM:
    """Returns queued replies and records the prompts it was given."""

    def __init__(self, replies: list[str], trace=None) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.trace = trace

    def complete(self, system: str, user: str, *, role: str = "generic", json_mode: bool = False):
        self.prompts.append(user)
        text = self._replies.pop(0) if self._replies else ""
        return Completion(
            text=text, prompt_tokens=1, completion_tokens=1, cost_cny=0.0, latency_s=0.0
        )


def valid_json(sub_questions: list[dict]) -> str:
    return json.dumps({"sub_questions": sub_questions}, ensure_ascii=False)


TWO_SUB = valid_json(
    [
        {
            "question": "smolagents 的抽象是什么？",
            "queries": ["smolagents 架构", "smolagents tool"],
            "kind": "concept",
        },
        {
            "question": "LangGraph 的抽象是什么？",
            "queries": ["LangGraph state graph"],
            "kind": "concept",
        },
    ]
)


def test_valid_reply_is_parsed_with_sequential_ids() -> None:
    plan = parse_plan(TWO_SUB, question=QUESTION, max_subquestions=5)
    assert [sq.id for sq in plan.sub_questions] == ["sq1", "sq2"]
    assert plan.sub_questions[0].queries == ["smolagents 架构", "smolagents tool"]
    assert plan.used_fallback is False


def test_markdown_fence_is_stripped() -> None:
    fenced = f"```json\n{TWO_SUB}\n```"
    plan = parse_plan(fenced, question=QUESTION, max_subquestions=5)
    assert len(plan.sub_questions) == 2


def test_bare_list_is_accepted() -> None:
    bare = json.dumps([{"question": "only one?", "queries": ["q"], "kind": "fact"}])
    plan = parse_plan(bare, question=QUESTION, max_subquestions=5)
    assert len(plan.sub_questions) == 1


def test_trims_to_max_subquestions() -> None:
    items = [{"question": f"q{i}?", "queries": [f"query {i}"], "kind": "concept"} for i in range(9)]
    plan = parse_plan(valid_json(items), question=QUESTION, max_subquestions=3)
    assert len(plan.sub_questions) == 3


def test_subquestion_without_queries_is_dropped() -> None:
    items = [
        {"question": "no queries here?", "queries": [], "kind": "concept"},
        {"question": "has queries?", "queries": ["q"], "kind": "fact"},
    ]
    plan = parse_plan(valid_json(items), question=QUESTION, max_subquestions=5)
    assert [sq.question for sq in plan.sub_questions] == ["has queries?"]


def test_duplicate_queries_are_removed_and_capped() -> None:
    items = [{"question": "what is it?", "queries": ["a", "a", "b", "c", "d", "e"]}]
    plan = parse_plan(valid_json(items), question=QUESTION, max_subquestions=5)
    assert plan.sub_questions[0].queries == ["a", "b", "c"]


def test_unknown_kind_falls_back_to_concept() -> None:
    items = [{"question": "what is it?", "queries": ["a"], "kind": "nonsense"}]
    plan = parse_plan(valid_json(items), question=QUESTION, max_subquestions=5)
    assert plan.sub_questions[0].kind == "concept"


@pytest.mark.parametrize("bad", ["not json at all", "", "{}", '{"sub_questions": []}'])
def test_unusable_replies_raise(bad: str) -> None:
    with pytest.raises(PlanningError):
        parse_plan(bad, question=QUESTION, max_subquestions=5)


def test_retry_once_then_succeed() -> None:
    llm = FakeLLM(["garbage", TWO_SUB])
    plan = make_plan(QUESTION, llm=llm, max_subquestions=5)
    assert len(plan.sub_questions) == 2
    assert len(llm.prompts) == 2
    assert "rejected" in llm.prompts[1]


def test_two_failures_fall_back(tmp_path) -> None:
    from deepscope.trace import TraceWriter

    with TraceWriter(tmp_path) as trace:
        llm = FakeLLM(["garbage", "still garbage"], trace=trace)
        plan = make_plan(QUESTION, llm=llm, max_subquestions=5)

    assert plan.used_fallback is True
    assert len(plan.sub_questions) == 1
    assert plan.sub_questions[0].queries == [QUESTION]
    assert "plan_fallback" in trace.path.read_text(encoding="utf-8")


def test_fallback_plan_shape() -> None:
    plan: Plan = fallback_plan("\n  what is MCP?  ")
    assert plan.sub_questions[0].question == "what is MCP?"
    assert plan.used_fallback is True


def test_empty_question_rejected() -> None:
    with pytest.raises(ValueError):
        make_plan("   ", llm=FakeLLM([TWO_SUB]))


def test_plan_exposes_flat_query_list() -> None:
    plan = parse_plan(TWO_SUB, question=QUESTION, max_subquestions=5)
    assert plan.queries == ["smolagents 架构", "smolagents tool", "LangGraph state graph"]
