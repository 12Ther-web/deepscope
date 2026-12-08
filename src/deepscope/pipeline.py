"""The end-to-end run: plan, research, synthesize, persist.

This module is deliberately thin. Each stage owns its own policy, and the only
decisions made here are about *stopping*:

* stop adding sub-questions once the evidence budget is full;
* stop the whole run before the next model call if the money budget is gone;
* always write a run directory, even when a stage failed, because a failed run
  with no trace is impossible to diagnose and impossible to quote honestly.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from deepscope.config import Settings, has_api_key
from deepscope.evidence import EvidenceStore
from deepscope.llm import BudgetExceeded, LLMClient
from deepscope.planner import Plan, make_plan
from deepscope.researcher import (
    MeteredLiteLLMModel,
    Progress,
    ResearchResult,
    research_sub_question,
)
from deepscope.synthesizer import Report, synthesize
from deepscope.trace import TraceWriter


class MissingCredentialError(RuntimeError):
    """No API key for the selected model."""


@dataclass
class RunOutput:
    """Everything one run produced, plus where it was written."""

    run_id: str
    run_dir: Path
    question: str
    plan: Plan
    report: Report
    evidence_count: int
    research: list[ResearchResult]
    cost_cny: float
    latency_s: float
    stopped_for_budget: bool = False


def run(
    question: str,
    *,
    settings: Settings | None = None,
    model_id: str | None = None,
    hitl: bool = False,
    progress: Progress | None = None,
) -> RunOutput:
    """Execute the pipeline for ``question`` and write artifacts to ``runs/``.

    ``progress`` receives short human-readable status lines as stages complete.
    A run takes one to five minutes, so a caller that prints nothing until the
    end is indistinguishable from a hung process.
    """
    settings = settings or Settings.from_env()
    model_id = model_id or settings.default_model

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    if not has_api_key(model_id):
        raise MissingCredentialError(
            f"no credential found for {model_id!r}; set the provider's API key"
        )

    started = time.perf_counter()

    with TraceWriter(settings.runs_dir) as trace:
        trace.emit("run_start", question=question, model_id=model_id, hitl=hitl)

        llm = LLMClient(model_id, trace=trace, max_cost_cny=settings.max_cost_cny)
        say(f"planning with {model_id} (first call loads the SDK, ~20s)...")
        plan = make_plan(question, llm=llm, max_subquestions=settings.max_subquestions)
        trace.emit(
            "plan",
            sub_questions=[
                {"id": sq.id, "question": sq.question, "queries": sq.queries, "kind": sq.kind}
                for sq in plan.sub_questions
            ],
            used_fallback=plan.used_fallback,
        )
        fallback_note = " (fallback plan)" if plan.used_fallback else ""
        say(f"plan: {len(plan.sub_questions)} sub-questions{fallback_note}")

        store = EvidenceStore(
            max_sources=settings.max_sources, max_chars=settings.max_content_chars
        )
        agent_model = MeteredLiteLLMModel(model_id, trace=trace)

        results: list[ResearchResult] = []
        stopped_for_budget = False
        total = len(plan.sub_questions)
        for index, sub_question in enumerate(plan.sub_questions, start=1):
            if store.is_full:
                trace.emit("stop", reason="evidence_budget_full")
                say("stop: evidence budget full")
                break
            if trace.totals.cost_cny >= settings.max_cost_cny:
                stopped_for_budget = True
                trace.emit("stop", reason="cost_budget_reached", spent=trace.totals.cost_cny)
                say(f"stop: cost budget reached ({trace.totals.cost_cny:.3f} CNY)")
                break

            say(f"[{index}/{total}] {sub_question.question}")
            result = research_sub_question(
                sub_question,
                store=store,
                settings=settings,
                trace=trace,
                model=agent_model,
                progress=progress,
            )
            results.append(result)
            say(
                f"    done in {result.latency_s:.1f}s, "
                f"+{result.sources_added} sources ({len(store)}/{settings.max_sources})"
            )

        say(f"writing the report from {len(store)} sources...")
        try:
            report = synthesize(question, plan, store, llm=llm)
        except BudgetExceeded as exc:
            stopped_for_budget = True
            trace.emit("stop", reason="cost_budget_reached_at_synthesis", error=str(exc))
            budget_note = (
                f"# {question}\n\n## 结论 / Summary\n\n"
                f"预算已用尽，未能生成终稿（{exc}）。\n"
            )
            report = Report(
                markdown=budget_note,
                citations_used=[],
                removed_citations=[],
                cost_cny=0.0,
                latency_s=0.0,
            )

        run_dir = trace.run_dir
        (run_dir / "report.md").write_text(report.markdown + "\n", encoding="utf-8")
        say(f"wrote {run_dir / 'report.md'}")
        (run_dir / "plan.json").write_text(
            json.dumps(
                {
                    "question": question,
                    "model_id": model_id,
                    "sub_questions": [sq.model_dump() for sq in plan.sub_questions],
                    "used_fallback": plan.used_fallback,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "sources.json").write_text(
            json.dumps(
                [
                    {"id": e.id, "url": e.url, "title": e.title, "kind": e.kind}
                    for e in store.items()
                ],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        latency_s = time.perf_counter() - started
        trace.emit(
            "report_written",
            path=str(run_dir / "report.md"),
            citations_used=report.citations_used,
            removed_citations=report.removed_citations,
            evidence_count=len(store),
        )

        return RunOutput(
            run_id=trace.run_id,
            run_dir=run_dir,
            question=question,
            plan=plan,
            report=report,
            evidence_count=len(store),
            research=results,
            cost_cny=trace.totals.cost_cny,
            latency_s=latency_s,
            stopped_for_budget=stopped_for_budget,
        )
