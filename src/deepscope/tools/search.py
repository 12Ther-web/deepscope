"""Web search tool backed by ddgs (no API key required).

Design notes:

* The tool returns **text** to the agent, because that is what an agent can
  read, but it also hands the structured hits to an optional ``sink``. The
  pipeline uses the sink to fill the evidence store, so citations come from
  parsed data rather than from re-parsing the agent's prose.
* Search providers rate-limit. We retry a small number of times with a backoff
  and, on final failure, return a readable error string instead of raising —
  an exception inside a tool call derails the whole agent step.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from smolagents import Tool

from deepscope.safety import assert_safe_url

Hit = dict[str, str]
Sink = Callable[[list[Hit]], None]


def _normalise(raw: Any) -> list[Hit]:
    """Convert a ddgs result into a stable ``{title, url, snippet}`` shape.

    Provider key names have moved between ddgs versions (``href`` vs ``url``),
    so normalise once here rather than at every call site.
    """
    hits: list[Hit] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        url = item.get("href") or item.get("url") or ""
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            continue
        hits.append(
            {
                "title": str(item.get("title") or "").strip(),
                "url": url,
                "snippet": str(item.get("body") or item.get("snippet") or "").strip(),
            }
        )
    return hits


class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the public web and return a ranked list of results. Each result "
        "has an index, a title, a URL and a short snippet. Use this to discover "
        "sources for a sub-question. This tool does not read page contents; to "
        "read a page, pass its URL to fetch_url."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "Search query, natural language, in any language.",
        },
        "max_results": {
            "type": "integer",
            "description": "How many results to return, between 1 and 10.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(
        self,
        max_results: int = 5,
        sink: Sink | None = None,
        error_sink: Sink | None = None,
        retries: int = 1,
        backoff_s: float = 1.0,
        timeout_s: float = 12.0,
    ) -> None:
        super().__init__()
        self.max_results = max(1, min(int(max_results), 10))
        self.sink = sink
        # Search providers fail in bursts. Without an error sink the failure is
        # invisible: the agent just gets no results and silently guesses URLs,
        # which looks like a slow run instead of a broken one.
        self.error_sink = error_sink
        self.retries = max(0, int(retries))
        self.backoff_s = backoff_s
        self.timeout_s = timeout_s

    def _search(self, query: str, limit: int) -> list[Hit]:
        from ddgs import DDGS

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                # An explicit timeout matters: the provider's default can hang
                # for ~20s per attempt, which turns one flaky search into a
                # minute of dead time before the agent even sees an error.
                with DDGS(timeout=self.timeout_s) as client:
                    return _normalise(client.text(query, max_results=limit))
            except Exception as exc:  # noqa: BLE001 - provider raises many types
                last_error = exc
                if attempt < self.retries:
                    time.sleep(self.backoff_s * (attempt + 1))
        raise RuntimeError(
            f"search failed after {self.retries + 1} attempts "
            f"({self.timeout_s}s timeout each): {last_error}"
        )

    def forward(self, query: str, max_results: int | None = None) -> str:
        """Run the search and format the hits for an agent to read."""
        limit = self.max_results if max_results is None else max(1, min(int(max_results), 10))
        if not query or not query.strip():
            return "ERROR: query is empty."

        try:
            hits = self._search(query.strip(), limit)
        except RuntimeError as exc:
            # Returned as text on purpose: a raised exception would abort the step.
            message = f"ERROR: {exc}"
            if self.error_sink is not None:
                self.error_sink(message)
            return message

        # Drop hits we would refuse to fetch anyway, so the agent never sees a
        # URL that later fails the SSRF guard.
        safe_hits: list[Hit] = []
        for hit in hits:
            try:
                assert_safe_url(hit["url"])
            except Exception:  # noqa: BLE001 - any rejection means "skip"
                continue
            safe_hits.append(hit)

        if self.sink is not None:
            self.sink(safe_hits)

        if not safe_hits:
            return f"No usable results for {query!r}."

        lines = [f"Found {len(safe_hits)} results for {query!r}:"]
        for i, hit in enumerate(safe_hits, start=1):
            lines.append(f"[{i}] {hit['title']}\n    {hit['url']}\n    {hit['snippet']}")
        return "\n".join(lines)
