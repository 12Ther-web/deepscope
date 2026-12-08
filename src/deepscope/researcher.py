"""Research one sub-question with a smolagents ``ToolCallingAgent``.

Why an agent and not a fixed "search then fetch" loop: the number of searches
and which pages are worth reading genuinely depends on the sub-question, and
that is the part an agent is good at. Everything the agent produces is funnelled
into the evidence store through tool sinks, so the report cites parsed sources
rather than prose the agent wrote from memory.

``ToolCallingAgent`` is used deliberately. ``CodeAgent`` would run
model-generated Python, and this agent reads untrusted web pages.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from smolagents import LiteLLMModel, ToolCallingAgent

from deepscope.config import Settings
from deepscope.evidence import EvidenceStore
from deepscope.models import estimate_cost_cny
from deepscope.planner import SubQuestionRecord
from deepscope.tools import FetchUrlTool, WebSearchTool
from deepscope.trace import TraceWriter

Progress = Callable[[str], None]

# How many sources one sub-question may contribute before we stop early.
SOURCES_PER_SUBQUESTION = 3
SEARCH_RESULTS_PER_QUERY = 3

TASK_TEMPLATE = """Research this sub-question and report what you found.

Sub-question: {question}
Starting search queries: {queries}

Rules:
1. Call web_search first. You may search again with your own phrasing.
2. Read the one or two most promising results with fetch_url. A result you did
   not read is not a source.
3. Stop once the sub-question is answered from at least one source you read.

Answer with at most four short bullets. After each bullet, put the exact URL it
came from. No preamble, no essay, no restating these rules."""


@dataclass
class ResearchResult:
    """What one sub-question produced."""

    sub_question_id: str
    answer: str
    latency_s: float
    sources_added: int


class MeteredLiteLLMModel(LiteLLMModel):
    """``LiteLLMModel`` that records every call's tokens and cost.

    smolagents does not expose per-call usage on the agent, only on the message
    it returns, so the only honest way to meter an agent run is to wrap
    ``generate`` and read ``ChatMessage.token_usage``.
    """

    def __init__(
        self,
        model_id: str,
        trace: TraceWriter | None = None,
        role: str = "researcher",
        **kwargs: object,
    ) -> None:
        super().__init__(model_id=model_id, **kwargs)
        self._trace = trace
        self._role = role

    def generate(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        started = time.perf_counter()
        message = super().generate(messages, **kwargs)
        latency_s = time.perf_counter() - started

        usage = getattr(message, "token_usage", None)
        prompt_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "output_tokens", 0) or 0)

        if self._trace is not None:
            self._trace.emit_llm(
                role=self._role,
                model_id=self.model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_cny=estimate_cost_cny(self.model_id, prompt_tokens, completion_tokens),
                latency_s=latency_s,
            )
        return message


def research_sub_question(
    sub_question: SubQuestionRecord,
    *,
    store: EvidenceStore,
    settings: Settings,
    trace: TraceWriter,
    model: LiteLLMModel,
    progress: Progress | None = None,
) -> ResearchResult:
    """Run the agent for one sub-question and fold what it read into ``store``."""
    candidates: dict[str, dict[str, str]] = {}
    before = len(store)
    searches = 0
    fetches = 0

    def on_search(hits: list[dict[str, str]]) -> None:
        nonlocal searches
        searches += 1
        for hit in hits:
            candidates.setdefault(hit["url"], hit)

    def on_search_error(message: str) -> None:
        # A failed search used to be invisible: the agent got nothing, silently
        # guessed a URL, and the run just looked slow.
        trace.emit("search_error", sub_question=sub_question.id, error=message)
        if progress is not None:
            progress(f"search failed ({message[:90]})")

    def on_page(document: dict[str, str]) -> None:
        nonlocal fetches
        fetches += 1
        added = store.add(document["url"], document["title"], document["text"])
        trace.emit(
            "evidence_page",
            sub_question=sub_question.id,
            url=document["url"],
            added=added is not None,
            evidence_id=added.id if added else None,
        )
        if progress is not None:
            status = f"source [{added.id}]" if added else "duplicate"
            progress(f"read {document['url'][:70]} -> {status}")

    search_tool = WebSearchTool(
        max_results=SEARCH_RESULTS_PER_QUERY,
        sink=on_search,
        error_sink=on_search_error,
    )
    fetch_tool = FetchUrlTool(
        max_bytes=settings.max_response_bytes,
        max_chars=settings.max_content_chars,
        timeout_s=settings.request_timeout_s,
        sink=on_page,
    )

    agent = ToolCallingAgent(
        tools=[search_tool, fetch_tool],
        model=model,
        max_steps=settings.max_steps,
        verbosity_level=0,
    )

    task = TASK_TEMPLATE.format(
        question=sub_question.question,
        queries=", ".join(sub_question.queries) or sub_question.question,
    )

    started = time.perf_counter()
    try:
        answer = str(agent.run(task))
    except Exception as exc:  # noqa: BLE001 - one bad sub-question must not kill the run
        answer = f"(researcher stopped early: {exc})"
        trace.emit("researcher_error", sub_question=sub_question.id, error=str(exc))
    latency_s = time.perf_counter() - started

    # If the agent never managed to read anything, fall back to the snippets we
    # already have so the report has something citable — and say so in the trace
    # so it is never mistaken for a normal run.
    if len(store) == before and candidates:
        for hit in list(candidates.values())[:SOURCES_PER_SUBQUESTION]:
            if store.add(hit["url"], hit["title"], hit["snippet"]) is not None:
                break
        trace.emit(
            "evidence_from_snippets",
            sub_question=sub_question.id,
            note="agent read no page; snippet used as low-grade evidence",
        )

    trace.emit(
        "research_step",
        sub_question=sub_question.id,
        searches=searches,
        fetches=fetches,
        sources_added=len(store) - before,
        latency_s=round(latency_s, 3),
    )

    return ResearchResult(
        sub_question_id=sub_question.id,
        answer=answer,
        latency_s=latency_s,
        sources_added=len(store) - before,
    )
