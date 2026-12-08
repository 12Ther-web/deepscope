"""Tests for the pipeline wiring.

Every stage is stubbed, so this checks orchestration and artifact writing
without network access, an API key, or any money.
"""

from __future__ import annotations

import json

import pytest

from deepscope import pipeline
from deepscope.config import Settings
from deepscope.planner import Plan, SubQuestionRecord
from deepscope.synthesizer import Report


def make_plan() -> Plan:
    return Plan(
        question="q?",
        sub_questions=[
            SubQuestionRecord(id="sq1", question="what is it?", queries=["query"], kind="concept"),
            SubQuestionRecord(id="sq2", question="why though?", queries=["query2"], kind="fact"),
        ],
    )


def patch_stages(monkeypatch: pytest.MonkeyPatch, *, add_evidence: bool = True) -> None:
    monkeypatch.setattr(pipeline, "has_api_key", lambda model_id: True)
    monkeypatch.setattr(pipeline, "make_plan", lambda *a, **k: make_plan())
    monkeypatch.setattr(pipeline, "MeteredLiteLLMModel", lambda *a, **k: object())

    def fake_research(sub_question, *, store, settings, trace, model, progress=None):
        if progress is not None:
            progress(f"reading for {sub_question.id}")
        if add_evidence:
            store.add("https://a.example/", "A", "body")
        trace.totals.cost_cny += 0.01
        return pipeline.ResearchResult(
            sub_question_id=sub_question.id,
            answer="answer",
            latency_s=0.01,
            sources_added=1,
        )

    monkeypatch.setattr(pipeline, "research_sub_question", fake_research)
    monkeypatch.setattr(
        pipeline,
        "synthesize",
        lambda *a, **k: Report(
            markdown="# Title\n\nFact [1].",
            citations_used=[1],
            removed_citations=[],
            cost_cny=0.01,
            latency_s=0.1,
        ),
    )


def test_run_writes_all_artifacts(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_stages(monkeypatch)
    settings = Settings(runs_dir=tmp_path, max_sources=4)

    output = pipeline.run("q?", settings=settings)

    assert output.evidence_count == 1
    assert output.run_dir.exists()
    assert (output.run_dir / "report.md").read_text(encoding="utf-8").startswith("# Title")
    plan_doc = json.loads((output.run_dir / "plan.json").read_text(encoding="utf-8"))
    assert [sq["id"] for sq in plan_doc["sub_questions"]] == ["sq1", "sq2"]
    sources = json.loads((output.run_dir / "sources.json").read_text(encoding="utf-8"))
    assert sources[0]["url"] == "https://a.example/"
    assert (output.run_dir / "trace.jsonl").exists()


def test_trace_records_the_whole_run(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_stages(monkeypatch)
    output = pipeline.run("q?", settings=Settings(runs_dir=tmp_path))

    kinds = [
        json.loads(line)["kind"]
        for line in (output.run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for expected in ("run_start", "plan", "report_written", "run_summary"):
        assert expected in kinds


def test_stops_when_evidence_budget_is_full(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_stages(monkeypatch)
    output = pipeline.run("q?", settings=Settings(runs_dir=tmp_path, max_sources=1))

    # max_sources=1 and the first sub-question fills it, so the second is skipped.
    assert len(output.research) == 1


def test_stops_when_cost_budget_is_reached(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_stages(monkeypatch)
    settings = Settings(runs_dir=tmp_path, max_sources=8, max_cost_cny=0.005)

    output = pipeline.run("q?", settings=settings)

    # The first fake research step pushes spend past the limit, so the loop stops.
    assert output.stopped_for_budget is True
    assert len(output.research) == 1


def test_missing_credential_raises(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "has_api_key", lambda model_id: False)
    with pytest.raises(pipeline.MissingCredentialError):
        pipeline.run("q?", settings=Settings(runs_dir=tmp_path))


def test_progress_is_reported_during_the_run(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_stages(monkeypatch)
    lines: list[str] = []

    pipeline.run("q?", settings=Settings(runs_dir=tmp_path), progress=lines.append)

    joined = "\n".join(lines)
    assert "planning with" in joined
    assert "[1/2]" in joined and "[2/2]" in joined
    assert "writing the report" in joined
    assert "wrote" in joined


def test_progress_is_optional(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_stages(monkeypatch)
    pipeline.run("q?", settings=Settings(runs_dir=tmp_path), progress=None)


def test_no_evidence_still_produces_a_report(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    patch_stages(monkeypatch, add_evidence=False)
    output = pipeline.run("q?", settings=Settings(runs_dir=tmp_path))
    assert output.evidence_count == 0
    assert (output.run_dir / "report.md").exists()
