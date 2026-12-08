"""Tests for the search tool's normalisation and its smolagents schema.

No network here: ``_normalise`` is pure, and ``forward`` short-circuits on an
empty query before touching the provider.
"""

from __future__ import annotations

import pytest

from deepscope.tools.search import WebSearchTool, _normalise

HREF_STYLE = [
    {"title": "A", "href": "https://a.example/x", "body": "snippet a"},
    {"title": "B", "href": "https://b.example/y", "body": "snippet b"},
]

URL_STYLE = [{"title": "C", "url": "https://c.example/z", "snippet": "snippet c"}]


def test_normalise_href_style() -> None:
    hits = _normalise(HREF_STYLE)
    assert [h["url"] for h in hits] == ["https://a.example/x", "https://b.example/y"]
    assert hits[0] == {
        "title": "A",
        "url": "https://a.example/x",
        "snippet": "snippet a",
    }


def test_normalise_url_style() -> None:
    hits = _normalise(URL_STYLE)
    assert hits[0]["url"] == "https://c.example/z"
    assert hits[0]["snippet"] == "snippet c"


def test_normalise_drops_non_http_entries() -> None:
    raw = [
        {"title": "bad", "href": "javascript:alert(1)"},
        {"title": "bad2", "href": ""},
        {"title": "ok", "href": "https://ok.example/"},
        "not a dict",
        None,
    ]
    hits = _normalise(raw)
    assert [h["url"] for h in hits] == ["https://ok.example/"]


def test_normalise_handles_empty_and_none() -> None:
    assert _normalise([]) == []
    assert _normalise(None) == []


def test_normalise_strips_whitespace() -> None:
    hits = _normalise([{"title": "  T  ", "href": "https://t.example/", "body": "  s  "}])
    assert hits[0]["title"] == "T"
    assert hits[0]["snippet"] == "s"


def test_smolagents_schema_is_complete() -> None:
    # smolagents validates these at class-definition time; assert them anyway so
    # a dependency upgrade that changes the contract fails a test, not a run.
    assert WebSearchTool.name == "web_search"
    assert isinstance(WebSearchTool.description, str) and WebSearchTool.description
    assert set(WebSearchTool.inputs) == {"query", "max_results"}
    assert WebSearchTool.output_type == "string"


def test_empty_query_returns_error_without_network() -> None:
    tool = WebSearchTool()
    assert tool.forward("   ") == "ERROR: query is empty."


@pytest.mark.parametrize("requested,expected", [(0, 1), (99, 10), (3, 3)])
def test_max_results_is_clamped(requested: int, expected: int) -> None:
    assert WebSearchTool(max_results=requested).max_results == expected


def test_sink_receives_parsed_hits() -> None:
    collected: list[list[dict[str, str]]] = []
    tool = WebSearchTool(sink=collected.append)
    tool._search = lambda query, limit: [  # type: ignore[method-assign]
        {"title": "A", "url": "https://8.8.8.8/", "snippet": "s"}
    ]
    output = tool.forward("anything")
    assert "Found 1 results" in output
    assert collected[0][0]["url"] == "https://8.8.8.8/"


def test_unsafe_hits_are_filtered_before_the_agent_sees_them() -> None:
    collected: list[list[dict[str, str]]] = []
    tool = WebSearchTool(sink=collected.append)
    tool._search = lambda query, limit: [  # type: ignore[method-assign]
        {"title": "internal", "url": "http://127.0.0.1/admin", "snippet": "s"},
        {"title": "ok", "url": "https://8.8.8.8/", "snippet": "s"},
    ]
    output = tool.forward("anything")
    assert "127.0.0.1" not in output
    assert [h["url"] for h in collected[0]] == ["https://8.8.8.8/"]


def test_search_failure_is_reported_to_the_error_sink() -> None:
    # A silent search failure is what made one run look like a hang, so the
    # failure has to reach the caller's reporting path.
    errors: list[str] = []
    tool = WebSearchTool(error_sink=errors.append)

    def boom(query: str, limit: int) -> list[dict[str, str]]:
        raise RuntimeError("search failed after 2 attempts: timeout")

    tool._search = boom  # type: ignore[method-assign]

    output = tool.forward("anything")

    assert output.startswith("ERROR:")
    assert errors and "timeout" in errors[0]


def test_timeout_and_retries_are_configurable() -> None:
    tool = WebSearchTool(retries=0, timeout_s=5.0)
    assert tool.retries == 0
    assert tool.timeout_s == 5.0
