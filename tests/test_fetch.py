"""Tests for the fetch tool: redirect safety, size caps, error surfacing.

All URLs are literal public IPs so the SSRF guard never needs DNS, which keeps
these tests offline.
"""

from __future__ import annotations

import pytest

from deepscope.tools.fetch import FetchUrlTool, extract_text

PUBLIC_A = "https://8.8.8.8/start"
PUBLIC_B = "https://1.1.1.1/end"
PRIVATE = "http://127.0.0.1/admin"


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None, encoding="utf-8") -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.encoding = encoding
        self.closed = False

    @property
    def is_redirect(self) -> bool:
        return self.status_code in (301, 302, 303, 307, 308) and "location" in self.headers

    def iter_content(self, chunk_size: int = 65536):
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, routes: dict[str, FakeResponse]) -> None:
        self.routes = routes
        self.requested: list[str] = []

    def get(self, url: str, **kwargs):
        self.requested.append(url)
        return self.routes[url]


def html_response(body_text: str = "hello world", title: str = "T") -> FakeResponse:
    html = f"<html><head><title>{title}</title></head><body><p>{body_text}</p></body></html>"
    return FakeResponse(
        body=html.encode("utf-8"),
        headers={"content-type": "text/html; charset=utf-8"},
    )


def test_follows_redirect_to_public_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "deepscope.tools.fetch.extract_text", lambda html, url: ("T", "extracted body")
    )
    session = FakeSession(
        {
            PUBLIC_A: FakeResponse(status_code=302, headers={"location": PUBLIC_B}),
            PUBLIC_B: html_response(),
        }
    )
    collected: list[dict[str, str]] = []
    tool = FetchUrlTool(session=session, sink=collected.append)

    output = tool.forward(PUBLIC_A)

    assert session.requested == [PUBLIC_A, PUBLIC_B]
    assert "extracted body" in output
    assert f"SOURCE: {PUBLIC_B}" in output
    assert collected[0]["url"] == PUBLIC_B


def test_redirect_into_private_address_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("deepscope.tools.fetch.extract_text", lambda html, url: ("T", "body"))
    session = FakeSession(
        {
            PUBLIC_A: FakeResponse(status_code=302, headers={"location": PRIVATE}),
        }
    )
    tool = FetchUrlTool(session=session)

    output = tool.forward(PUBLIC_A)

    assert output.startswith("ERROR:")
    assert PRIVATE not in session.requested  # never actually requested


def test_direct_private_url_is_refused() -> None:
    session = FakeSession({})
    tool = FetchUrlTool(session=session)
    assert tool.forward(PRIVATE).startswith("ERROR:")
    assert session.requested == []


def test_too_many_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("deepscope.tools.fetch.extract_text", lambda html, url: ("T", "b"))
    session = FakeSession(
        {PUBLIC_A: FakeResponse(status_code=307, headers={"location": PUBLIC_A})}
    )
    tool = FetchUrlTool(session=session, max_redirects=2)
    output = tool.forward(PUBLIC_A)
    assert "redirects" in output
    assert len(session.requested) == 3


def test_size_cap_truncates_while_reading() -> None:
    session = FakeSession({PUBLIC_A: FakeResponse(body=b"x" * 5000)})
    tool = FetchUrlTool(session=session, max_bytes=1000)
    response = session.get(PUBLIC_A)
    assert len(tool._read_capped(response)) == 1000


def test_http_error_is_reported_as_text() -> None:
    session = FakeSession({PUBLIC_A: FakeResponse(status_code=404)})
    tool = FetchUrlTool(session=session)
    assert tool.forward(PUBLIC_A).startswith("ERROR: HTTP 404")


def test_binary_content_type_is_refused() -> None:
    session = FakeSession(
        {PUBLIC_A: FakeResponse(body=b"%PDF", headers={"content-type": "application/pdf"})}
    )
    tool = FetchUrlTool(session=session)
    output = tool.forward(PUBLIC_A)
    assert "unsupported content type" in output


def test_empty_extraction_is_reported_not_invented(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("deepscope.tools.fetch.extract_text", lambda html, url: ("", ""))
    session = FakeSession({PUBLIC_A: html_response()})
    tool = FetchUrlTool(session=session)
    output = tool.forward(PUBLIC_A)
    assert "no readable text extracted" in output


def test_text_is_truncated_to_char_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "deepscope.tools.fetch.extract_text", lambda html, url: ("T", "y" * 500)
    )
    session = FakeSession({PUBLIC_A: html_response()})
    collected: list[dict[str, str]] = []
    tool = FetchUrlTool(session=session, max_chars=100, sink=collected.append)
    output = tool.forward(PUBLIC_A)
    assert collected[0]["text"] == "y" * 100
    assert len(output) < 200


def test_empty_url_argument() -> None:
    assert FetchUrlTool().forward("  ") == "ERROR: url is empty."


def test_extract_text_on_a_real_article() -> None:
    article = " ".join(
        [
            "Retrieval augmented generation combines a retriever with a generator.",
            "The retriever selects passages from an index built over a corpus.",
            "The generator conditions on those passages when producing an answer.",
            "This reduces hallucination because the model can ground its output.",
            "Citation support is the fraction of claims a source actually backs.",
            "Coverage measures how many planned sub-questions were answered.",
        ]
        * 3
    )
    html = (
        "<html><head><title>Evaluating RAG</title></head><body><article>"
        f"<h1>Evaluating RAG</h1><p>{article}</p></article></body></html>"
    )
    title, text = extract_text(html, "https://example.org/rag")
    assert title == "Evaluating RAG"
    assert "retriever" in text.lower()


def test_smolagents_schema_is_complete() -> None:
    assert FetchUrlTool.name == "fetch_url"
    assert isinstance(FetchUrlTool.description, str) and FetchUrlTool.description
    assert set(FetchUrlTool.inputs) == {"url"}
    assert FetchUrlTool.output_type == "string"
