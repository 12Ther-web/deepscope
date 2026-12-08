# deepscope

Deep research agent with citation verification, built on [smolagents](https://github.com/huggingface/smolagents).

> **Status: M0 scaffold.** The interface and repo hygiene exist; the pipeline lands in v0.1.
> See [`HANDOFF.md`](../HANDOFF.md) for the full plan and milestones.

## What it will do

```
question → Planner splits sub-questions → Researcher retrieves and reads
        → EvidenceStore pools numbered sources → Synthesizer writes with [n] citations
        → Verifier checks each claim against its source → HITL approval → final report
```

The point is not "an LLM writes a report". The point is **every factual claim carries a
citation that a mechanical check can confirm or refute**, and the eval harness measures
whether that actually holds versus a naive baseline.

## Architecture

```mermaid
flowchart LR
  Q[Question] --> P[Planner]
  P --> R[Researcher x N]
  R --> T[Tools: search / fetch / pdf / arxiv / github]
  R --> E[(EvidenceStore)]
  E --> S[Synthesizer]
  S --> V[Verifier]
  V --> H{HITL approval}
  H --> F[Final report]
  P & R & S & V --> TR[(Trace JSONL)]
```

## Quickstart

```bash
uv sync --group dev
cp .env.example .env          # then fill in DEEPSEEK_API_KEY
uv run deepscope "smolagents vs LangGraph"
```

## Evaluation

Not yet measured. Target from the plan: 20 questions, baseline (single search + one LLM call)
vs pipeline, reporting citation support rate, coverage, latency and cost per report.

| Metric | Baseline | deepscope |
|---|---|---|
| Citation support | — | — |
| Coverage | — | — |
| Cost (CNY/report) | — | — |
| Latency (s) | — | — |

## Safety

- SSRF guard: no loopback, link-local, or private-range URLs.
- Response bodies capped at 2 MB; extracted text truncated to 6k chars.
- Fetched web content is treated as **data, never as instructions** (prompt-injection notice).

## Attribution

Built on [smolagents](https://github.com/huggingface/smolagents) (Apache 2.0).
Design inspired by [gpt-researcher](https://github.com/assafelovic/gpt-researcher) (Apache 2.0).
See [`ATTRIBUTION.md`](ATTRIBUTION.md).

## License

MIT — see [`LICENSE`](LICENSE).
