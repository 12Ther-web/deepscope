# Attribution

`deepscope` is MIT-licensed original code. It stands on two Apache-2.0 projects.

## smolagents — Hugging Face

- Upstream: https://github.com/huggingface/smolagents
- License: Apache License 2.0
- Used as: a **runtime dependency**. `deepscope` imports `ToolCallingAgent`, `Tool` and the
  model adapters. It does not vendor or copy source files.
- Why: the agent loop, tool-call parsing and model adapters are solved; the interesting work
  here is planning, evidence management, citation verification and evaluation.
- Deliberately not used: `CodeAgent`, because it executes model-generated Python and this
  project fetches untrusted web content.

## gpt-researcher

- Upstream: https://github.com/assafelovic/gpt-researcher
- License: Apache License 2.0
- Used as: **design reference only** — no code copied. Influenced the pipeline shape
  (plan → retrieve → synthesize) and the "tavily-style" tool split.

## Other dependencies

`ddgs`, `trafilatura`, `pypdf`, `arxiv`, `litellm`, `diskcache`, `structlog`, `streamlit`,
`pydantic` — all installed as dependencies under their own licenses (MIT / BSD / Apache 2.0).

---

What is original here: the planner's sub-question schema, the evidence store's source
grading and dedupe, the citation-resolution logic, the verifier's claim/source checking,
the trace format, the SSRF guard, and the evaluation harness.
