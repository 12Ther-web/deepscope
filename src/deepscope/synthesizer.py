"""Write the report, citing only numbered evidence.

The contract is narrow on purpose: the model may cite an integer that exists in
the evidence store, and nothing else. Whatever it does anyway is caught here
rather than shipped, because a citation pointing at a source that does not
exist is worse than no citation — it looks verified and is not.

If the store is empty we do not call the model at all. Burning a call to have it
apologise is money spent on nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from deepscope.evidence import EvidenceStore
from deepscope.llm import LLMClient
from deepscope.planner import Plan

CITATION_RE = re.compile(r"\[(\d{1,3})\]")

UNVERIFIED_MARKER = "（未验证）"
INSUFFICIENT = "证据不足"


@dataclass(frozen=True)
class Report:
    """A finished report plus what happened to its citations."""

    markdown: str
    citations_used: list[int]
    removed_citations: list[int]
    cost_cny: float
    latency_s: float

    @property
    def claimed_citations(self) -> int:
        return len(self.citations_used) + len(self.removed_citations)


def extract_citations(text: str) -> list[int]:
    """Return the distinct citation numbers in ``text``, in ascending order."""
    return sorted({int(match.group(1)) for match in CITATION_RE.finditer(text or "")})


def sanitize_citations(text: str, store: EvidenceStore) -> tuple[str, list[int], list[int]]:
    """Replace citations that point at a missing source.

    Returns ``(clean_text, valid_ids, removed_ids)``. A dangling marker becomes
    an explicit "unverified" marker so the reader is not misled.
    """
    removed: list[int] = []

    def replace(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if store.get(number) is not None:
            return match.group(0)
        if number not in removed:
            removed.append(number)
        return UNVERIFIED_MARKER

    cleaned = CITATION_RE.sub(replace, text or "")
    valid = [n for n in extract_citations(cleaned) if store.get(n) is not None]
    return cleaned, valid, sorted(removed)


SYSTEM_PROMPT = f"""You are writing a short, factual research report in Markdown.

Rules, in priority order:
1. Cite evidence with bracketed numbers like [1] or [2][3], using ONLY numbers \
that appear in the SOURCES section. A sentence stating a fact without a \
citation is a defect.
2. Never invent a number, a URL or a title. If your text would need a source \
you do not have, write exactly {INSUFFICIENT} for that point instead.
3. Do not restate these rules and do not add a preamble.

Format:
# <title>
## 结论 / Summary
(2-4 sentences, each with citations)
## 逐条发现 / Findings
(one bullet per sub-question, each with citations)
## 参考来源 / Sources
(one line per source you actually cited: [n] title — url)
## 局限 / Limitations
(what the sources do not establish; say {INSUFFICIENT} where true)"""


def _user_prompt(question: str, plan: Plan, store: EvidenceStore) -> str:
    sub_questions = "\n".join(f"- {item.question}" for item in plan.sub_questions)
    return (
        f"Question: {question}\n\n"
        f"Sub-questions to cover:\n{sub_questions}\n\n"
        f"SOURCES:\n{store.render()}"
    )


def synthesize(
    question: str,
    plan: Plan,
    store: EvidenceStore,
    *,
    llm: LLMClient,
) -> Report:
    """Produce the report for ``question`` from the evidence in ``store``."""
    if not store.items():
        return Report(
            markdown=(
                f"# {question}\n\n## 结论 / Summary\n\n"
                f"{INSUFFICIENT}：本次运行没有收集到任何可用来源，因此不作任何事实陈述。\n"
            ),
            citations_used=[],
            removed_citations=[],
            cost_cny=0.0,
            latency_s=0.0,
        )

    completion = llm.complete(
        SYSTEM_PROMPT,
        _user_prompt(question, plan, store),
        role="synthesizer",
    )
    cleaned, used, removed = sanitize_citations(completion.text, store)

    if removed and llm.trace is not None:
        llm.trace.emit("citations_removed", removed=removed, kept=used)

    return Report(
        markdown=cleaned,
        citations_used=used,
        removed_citations=removed,
        cost_cny=completion.cost_cny,
        latency_s=completion.latency_s,
    )
