"""Turn one question into a small set of research sub-questions.

The planner is the cheapest place to fail. Everything downstream — searches,
fetches, the final prompt — is proportional to how many sub-questions and
queries come out of here, so the schema is validated hard and the output is
capped before a single search is issued.

Validation is not decoration: an LLM asked for JSON regularly returns markdown
fences, a bare list instead of an object, or five queries where two were
requested. All three are handled explicitly rather than crashing mid-run.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from deepscope.llm import LLMClient

MAX_QUERIES_PER_SUBQUESTION = 3


class SubQuestion(BaseModel):
    """One research sub-question with the queries that should answer it."""

    question: str = Field(min_length=3)
    queries: list[str] = Field(default_factory=list)
    kind: str = "concept"

    @field_validator("queries")
    @classmethod
    def _clean_queries(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for query in value:
            text = (query or "").strip()
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned[:MAX_QUERIES_PER_SUBQUESTION]

    @field_validator("kind")
    @classmethod
    def _normalise_kind(cls, value: str) -> str:
        allowed = {"concept", "comparison", "landscape", "fact", "howto"}
        text = (value or "").strip().lower()
        return text if text in allowed else "concept"


class SubQuestionRecord(BaseModel):
    """A sub-question after the planner has assigned a stable id."""

    id: str
    question: str
    queries: list[str]
    kind: str


class Plan(BaseModel):
    """The planner's output."""

    question: str
    sub_questions: list[SubQuestionRecord]
    used_fallback: bool = False

    @property
    def queries(self) -> list[str]:
        seen: list[str] = []
        for record in self.sub_questions:
            for query in record.queries:
                if query not in seen:
                    seen.append(query)
        return seen


class PlanningError(RuntimeError):
    """The model did not produce a usable plan."""


SYSTEM_PROMPT = """You are a research planner. Break the user's technical question into \
{max_sub} or fewer independent sub-questions that together answer it.

Reply with a single JSON object and nothing else. Shape:

{{"sub_questions": [
  {{"question": "<what to find out, as a question>",
    "queries": ["<search query>", "<search query>"],
    "kind": "concept|comparison|landscape|fact|howto"}}
]}}

Rules:
- Each sub-question gets 1 to {max_queries} short search queries.
- Sub-questions must be answerable from public web pages, papers or repositories.
- Do not number them and do not add commentary."""


def _strip_fences(text: str) -> str:
    """Remove a ```json ... ``` wrapper if the model added one."""
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    return match.group(1).strip() if match else stripped


def parse_plan(text: str, *, question: str, max_subquestions: int) -> Plan:
    """Parse and validate a planner response.

    Raises:
        PlanningError: unparseable JSON, wrong shape, or no usable sub-questions.
    """
    payload = _strip_fences(text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise PlanningError(f"planner did not return JSON: {exc}") from exc

    if isinstance(data, list):
        # A bare list of sub-questions is a common near-miss; accept it.
        data = {"sub_questions": data}
    if not isinstance(data, dict):
        raise PlanningError(f"expected a JSON object, got {type(data).__name__}")

    raw_items: Any = data.get("sub_questions", [])
    if not isinstance(raw_items, list) or not raw_items:
        raise PlanningError("planner returned no sub_questions")

    records: list[SubQuestionRecord] = []
    for item in raw_items[:max_subquestions]:
        if not isinstance(item, dict):
            continue
        try:
            sub = SubQuestion.model_validate(item)
        except ValidationError:
            continue
        if not sub.queries:
            # Without a query this sub-question cannot gather any evidence.
            continue
        records.append(
            SubQuestionRecord(
                id=f"sq{len(records) + 1}",
                question=sub.question.strip(),
                queries=sub.queries,
                kind=sub.kind,
            )
        )

    if not records:
        raise PlanningError("no usable sub-questions after validation")
    return Plan(question=question, sub_questions=records)


def fallback_plan(question: str, *, max_queries: int = MAX_QUERIES_PER_SUBQUESTION) -> Plan:
    """A one-sub-question plan used when the model fails twice.

    Deliberately dumb: the run still produces a report, and the trace records
    that planning degraded, so nobody mistakes it for a normal run.
    """
    queries = [question.strip()][:max_queries]
    return Plan(
        question=question,
        sub_questions=[
            SubQuestionRecord(
                id="sq1",
                question=question.strip(),
                queries=queries,
                kind="concept",
            )
        ],
        used_fallback=True,
    )


def make_plan(
    question: str,
    *,
    llm: LLMClient,
    max_subquestions: int = 5,
    max_queries: int = MAX_QUERIES_PER_SUBQUESTION,
) -> Plan:
    """Ask the model for a plan, retry once, then fall back."""
    if not question or not question.strip():
        raise ValueError("question is empty")
    question = question.strip()

    system = SYSTEM_PROMPT.format(max_sub=max_subquestions, max_queries=max_queries)
    user = f"Question: {question}"

    last_error: Exception | None = None
    for attempt in range(2):
        completion = llm.complete(system, user, role="planner", json_mode=True)
        try:
            plan = parse_plan(
                completion.text,
                question=question,
                max_subquestions=max_subquestions,
            )
        except PlanningError as exc:
            last_error = exc
            if attempt == 0:
                # One retry, with the failure quoted back. Cheaper than a repair
                # call and usually enough.
                user = (
                    f"{user}\n\nYour previous reply was rejected: {exc}.\n"
                    "Return only the JSON object described in the instructions."
                )
            continue
        return plan

    plan = fallback_plan(question, max_queries=max_queries)
    if llm.trace is not None:
        llm.trace.emit("plan_fallback", question=question, error=str(last_error))
    return plan
