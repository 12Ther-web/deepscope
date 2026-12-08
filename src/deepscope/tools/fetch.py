"""Fetch one web page and extract its readable main text.

Two rules make this tool safe to point at search results:

1. **Every hop is validated.** A redirect is a fresh URL and gets the full SSRF
   check, because the common trick is a public URL that redirects to something
   internal. ``allow_redirects=False`` puts us in control of the hops.
2. **The body is capped while it is being read**, not after. A 500 MB file
   behind a 2 MB budget must never be fully downloaded.

Extracted text is truncated to a character budget because it goes straight into
a prompt, where the tail would cost money and crowd out other sources.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin

import requests
import trafilatura
from smolagents import Tool

from deepscope.safety import assert_safe_url

USER_AGENT = (
    "Mozilla/5.0 (compatible; deepscope/0.1; +https://github.com/12Ther-web/deepscope)"
)

ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")

Doc = dict[str, str]
Sink = Callable[[Doc], None]


class FetchError(RuntimeError):
    """A page could not be fetched or read within the limits."""


def extract_text(html: str, url: str) -> tuple[str, str]:
    """Return ``(title, main_text)`` for an HTML document.

    ``main_text`` is empty when trafilatura finds nothing that looks like an
    article — boilerplate-only pages, JS-rendered shells, PDF viewers. The
    caller decides what that means; we do not silently invent text.
    """
    title = ""
    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
        if meta is not None:
            title = (meta.title or "").strip()
    except Exception:  # noqa: BLE001 - metadata is best effort
        title = ""

    try:
        text = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
        )
    except Exception:  # noqa: BLE001 - extraction is best effort
        text = ""
    return title, (text or "").strip()


class FetchUrlTool(Tool):
    name = "fetch_url"
    description = (
        "Download one public http(s) page and return its main readable text. "
        "Use this after web_search to actually read a source. Only pages under "
        "a few megabytes are supported, and only html or plain text."
    )
    inputs = {
        "url": {
            "type": "string",
            "description": "Absolute http(s) URL to read, taken from web_search results.",
        }
    }
    output_type = "string"

    def __init__(
        self,
        max_bytes: int = 2 * 1024 * 1024,
        max_chars: int = 6000,
        timeout_s: float = 20.0,
        max_redirects: int = 5,
        sink: Sink | None = None,
        session: Any | None = None,
    ) -> None:
        super().__init__()
        self.max_bytes = int(max_bytes)
        self.max_chars = int(max_chars)
        self.timeout_s = float(timeout_s)
        self.max_redirects = max(0, int(max_redirects))
        self.sink = sink
        self.session = session or requests.Session()

    def _read_capped(self, response: Any) -> bytes:
        """Read at most ``max_bytes`` from a streamed response."""
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            remaining = self.max_bytes - total
            if remaining <= 0:
                break
            chunks.append(chunk[:remaining])
            total += min(len(chunk), remaining)
        return b"".join(chunks)

    def fetch(self, url: str) -> tuple[str, str, str]:
        """Fetch ``url`` following validated redirects. Returns (final_url, title, text)."""
        current = url
        for _ in range(self.max_redirects + 1):
            # Re-validate on every hop: the redirect target is a new URL.
            assert_safe_url(current)

            response = self.session.get(
                current,
                timeout=self.timeout_s,
                allow_redirects=False,
                stream=True,
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9"},
            )

            if response.is_redirect:
                location = response.headers.get("location", "")
                if not location:
                    raise FetchError(f"redirect without a Location header from {current}")
                next_url = urljoin(current, location)
                try:
                    response.close()
                except Exception:  # noqa: BLE001
                    pass
                current = next_url
                continue

            if response.status_code >= 400:
                raise FetchError(f"HTTP {response.status_code} for {current}")

            raw_type = response.headers.get("content-type") or ""
            content_type = raw_type.split(";")[0].strip().lower()
            if content_type and not content_type.startswith(ALLOWED_CONTENT_TYPES):
                raise FetchError(f"unsupported content type {content_type!r} for {current}")

            body = self._read_capped(response)
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass

            encoding = getattr(response, "encoding", None) or "utf-8"
            try:
                document = body.decode(encoding, errors="replace")
            except LookupError:
                document = body.decode("utf-8", errors="replace")

            title, text = extract_text(document, current)
            return current, title, text

        raise FetchError(f"more than {self.max_redirects} redirects starting at {url}")

    def forward(self, url: str) -> str:
        """Fetch and return the page text, prefixed with its source header."""
        if not url or not url.strip():
            return "ERROR: url is empty."

        try:
            final_url, title, text = self.fetch(url.strip())
        except Exception as exc:  # noqa: BLE001 - returned as text so the step survives
            return f"ERROR: {exc}"

        if not text:
            return (
                f"ERROR: no readable text extracted from {final_url} "
                "(the page may be JavaScript-rendered or boilerplate-only)."
            )

        truncated = text[: self.max_chars]
        if self.sink is not None:
            self.sink({"url": final_url, "title": title, "text": truncated})

        header = f"SOURCE: {final_url}"
        if title:
            header += f"\nTITLE: {title}"
        return f"{header}\n\n{truncated}"
