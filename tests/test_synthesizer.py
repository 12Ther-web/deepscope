"""Tests for citation extraction, sanitising and report assembly."""

from __future__ import annotations

import pytest

from deepscope.evidence import EvidenceStore
from deepscope.llm import Completion
from deepscope.planner import Plan, SubQuestionRecord
from deepscope.synthesizer import (
    INSUFFICIENT,
    UNVERIFIED_MARKER,
    extract_citations,
    sanitize_citations,
    synthesize,
)


def make_store() -> EvidenceStore:
    store = EvidenceStore()
    store.add("https://a.example/", "A", "body a")
    store.add("https://b.example/", "B", "body b")
    return store


def make_plan() -> Plan:
    return Plan(
        question="q?",
        sub_questions=[
            SubQuestionRecord(id="sq1", question="sub?", queries=["query"], kind="concept")
        ],
    )


class RecordingLLM:
    def __init__(self, reply: str, trace=None) -> None:
        self.reply = reply
        self.trace = trace
        self.calls = 0

    def complete(self, system: str, user: str, *, role: str = "generic", json_mode: bool = False):
        self.calls += 1
        return Completion(
            text=self.reply,
            prompt_tokens=10,
            completion_tokens=5,
            cost_cny=0.001,
            latency_s=0.1,
        )


class ExplodingLLM:
    trace = None

    def complete(self, *args, **kwargs):
        raise AssertionError("the model must not be called")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("a [1] b [2]", [1, 2]),
        ("[3][1][3]", [1, 3]),
        ("no citations", []),
        ("", []),
        ("[01] padded", [1]),
    ],
)
def test_extract_citations(text: str, expected: list[int]) -> None:
    assert extract_citations(text) == expected


def test_sanitize_keeps_valid_and_marks_invalid() -> None:
    store = make_store()
    cleaned, used, removed = sanitize_citations("Fact [1] and bogus [9].", store)
    assert used == [1]
    assert removed == [9]
    assert "[1]" in cleaned
    assert "[9]" not in cleaned
    assert UNVERIFIED_MARKER in cleaned


def test_sanitize_with_no_invalid_numbers_is_a_no_op() -> None:
    store = make_store()
    text = "Both agree [1][2]."
    cleaned, used, removed = sanitize_citations(text, store)
    assert cleaned == text
    assert used == [1, 2]
    assert removed == []


def test_empty_store_returns_report_without_calling_the_model() -> None:
    report = synthesize("q?", make_plan(), EvidenceStore(), llm=ExplodingLLM())
    assert report.cost_cny == 0.0
    assert report.citations_used == []
    assert INSUFFICIENT in report.markdown


def test_synthesize_reports_citations_and_cost() -> None:
    llm = RecordingLLM("# Title\n\nFact one [1]. Fact two [2]. Bogus [7].")
    report = synthesize("q?", make_plan(), make_store(), llm=llm)
    assert llm.calls == 1
    assert report.citations_used == [1, 2]
    assert report.removed_citations == [7]
    assert report.cost_cny == 0.001
    assert "[7]" not in report.markdown


def test_synthesize_prompt_contains_every_source(tmp_path) -> None:
    captured: dict[str, str] = {}

    class CapturingLLM:
        trace = None

        def complete(self, system, user, *, role="generic", json_mode=False):
            captured["user"] = user
            return Completion(
                text="[1]",
                prompt_tokens=1,
                completion_tokens=1,
                cost_cny=0.0,
                latency_s=0.0,
            )

    synthesize("what is X?", make_plan(), make_store(), llm=CapturingLLM())
    assert "https://a.example/" in captured["user"]
    assert "https://b.example/" in captured["user"]
    assert "[1]" in captured["user"] and "[2]" in captured["user"]


def test_removed_citations_are_traced(tmp_path) -> None:
    from deepscope.trace import TraceWriter

    with TraceWriter(tmp_path) as trace:
        llm = RecordingLLM("Fact [1] and [42].", trace=trace)
        synthesize("q?", make_plan(), make_store(), llm=llm)

    logged = trace.path.read_text(encoding="utf-8")
    assert "citations_removed" in logged
    assert "42" in logged
