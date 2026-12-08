# deepscope

Deep research agent with citation verification, built on [smolagents](https://github.com/huggingface/smolagents).

Give it a technical question and it returns a Markdown report where **every factual claim
carries a numbered citation to a page it actually fetched**, and citations that do not
resolve are removed rather than printed.

## Status

| Stage | State |
|---|---|
| End-to-end run (plan → research → synthesize) | working, `v0.1` |
| Evidence store, SSRF guard, cost accounting, trace | working |
| Verifier (claim-by-claim source check) | not yet |
| Evaluation harness (20 questions, baseline vs pipeline) | not yet |
| Streamlit UI | not yet |

## What it does

```
question
  → Planner      splits it into ≤5 sub-questions, each with search queries (JSON, validated)
  → Researcher    one ToolCallingAgent per sub-question, reads pages with fetch_url
  → EvidenceStore dedupes by normalised URL, grades the source, assigns [1]..[n]
  → Synthesizer   writes the report, allowed to cite only existing ids
  → Verifier      (v0.2)
  → report.md + sources.json + plan.json + trace.jsonl
```

## A real run

Measured on 2026-12-08, DeepSeek-chat, one machine, no retries:

| Question | Sources read | Citations | Dangling removed | Cost (CNY) | Latency |
|---|---|---|---|---|---|
| smolagents 和 LangGraph 的核心区别是什么？ | 4 | 4 | 0 | 0.067 | 32.6 s |
| 2026 年主流的开源 AI Agent 框架有哪些？ | 8 | 8 | 0 | 0.146 | 62.1 s |

All sources in both runs came from pages that were fetched and parsed, not from search
snippets — the trace records which, per URL.

In the second run the agent surfaced a real contradiction instead of smoothing it over:
a secondary article claimed every listed framework was MIT/Apache-2.0, while GitHub
showed `microsoft/autogen` under CC BY 4.0. The report flags the disagreement and marks
that licence conclusion as insufficiently evidenced.

## Quickstart

```bash
uv sync --group dev
cp .env.example .env          # then fill in DEEPSEEK_API_KEY
uv run deepscope "your question here"
```

Windows note: run it from PowerShell; the CLI forces UTF-8 so non-ASCII output does not
crash on a GBK console.

Artifacts land in `runs/<run_id>/`:

```
report.md     the report
sources.json  every source, its id and its grade
plan.json     the sub-questions and queries actually used
trace.jsonl   one JSON object per event: model calls, tokens, cost, tool results
```

`trace.jsonl` is the source of truth for the cost and latency numbers above.

## Design decisions worth knowing

- **Only `ToolCallingAgent`, never `CodeAgent`.** The researcher reads untrusted web
  pages; letting the model execute generated Python on that input is not a trade worth
  making here.
- **The budget is checked before each model call**, so a run stops one call early
  instead of overspending and noticing afterwards.
- **Unknown models have no price**, and cost estimation raises rather than returning
  zero — a zero-cost column in an evaluation table would be a lie.
- **Every redirect hop is re-validated** by the SSRF guard, and response bodies are
  capped while streaming, not after download.
- **Fetched text is data, never instructions.** Tool output is wrapped as source material
  and the synthesizer is told to cite it, not obey it.

## Safety

- SSRF guard: rejects non-http(s), non-80/443 ports, embedded credentials, and any host
  resolving to loopback / private / link-local / CGNAT / unique-local / cloud-metadata
  addresses. Redirect targets are re-checked.
- Response bodies capped at 2 MB; extracted text truncated to 6000 chars per source.
- At most 8 sources, 5 sub-questions, 6 agent steps, 2 CNY per run.
- No credentials in the repository; a pre-commit hook rejects staged API keys.

## Attribution

Built on [smolagents](https://github.com/huggingface/smolagents) (Apache 2.0).
Design inspired by [gpt-researcher](https://github.com/assafelovic/gpt-researcher) (Apache 2.0).
See [`ATTRIBUTION.md`](ATTRIBUTION.md).

## License

MIT — see [`LICENSE`](LICENSE).
