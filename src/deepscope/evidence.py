"""The evidence pool.

Everything the report is allowed to claim must come from here. The store owns
three decisions that the rest of the codebase is not allowed to make on its own:

* **Deduplication** — the same page reached through two queries is one source,
  not two. URLs are normalised so tracking parameters and fragments do not
  create twins.
* **Grading** — a paper and a random blog post are not equally good support,
  so each source carries a kind that the synthesizer prompt can weigh.
* **Numbering** — citation markers in the report are these ids, assigned once,
  in insertion order. Nothing else may invent a citation number.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "ref",
        "ref_src",
        "fbclid",
        "gclid",
        "spm",
        "from",
    }
)

# Host suffixes that indicate the source is authoritative for its own claims.
PAPER_SUFFIXES = frozenset({"arxiv.org", "acm.org", "ieee.org", "nature.com"})

OFFICIAL_SUFFIXES = (
    "github.com",
    "docs.python.org",
    "pypi.org",
    "huggingface.co",
    "openai.com",
    "deepseek.com",
    "anthropic.com",
    "arxiv.org",
    "acm.org",
    "ieee.org",
    "nature.com",
    "sciencedirect.com",
    "microsoft.com",
    "google.com",
    "meta.com",
    "qwen.ai",
    "aliyun.com",
)

# Communities and personal blogs: useful, but not authoritative.
BLOG_SUFFIXES = (
    "zhihu.com",
    "juejin.cn",
    "csdn.net",
    "cnblogs.com",
    "medium.com",
    "dev.to",
    "substack.com",
    "infoq.com",
    "36kr.com",
    "sspai.com",
    "reddit.com",
    "news.ycombinator.com",
    "stackoverflow.com",
)

KIND_OFFICIAL = "official"
KIND_PAPER = "paper"
KIND_BLOG = "blog"
KIND_WEB = "web"


@dataclass(frozen=True)
class Evidence:
    """One numbered source."""

    id: int
    url: str
    title: str
    kind: str
    text: str

    def header(self) -> str:
        title = self.title or "(untitled)"
        return f"[{self.id}] {title} — {self.kind}\n{self.url}"


def normalize_url(url: str) -> str:
    """Return a dedupe key for ``url``.

    Lowercases scheme and host, drops the fragment, drops tracking query
    parameters, sorts the remaining ones, and removes a trailing slash. Two URLs
    that fetch the same page must produce the same key.
    """
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if parts.port and not (
        (scheme == "http" and parts.port == 80) or (scheme == "https" and parts.port == 443)
    ):
        host = f"{host}:{parts.port}"

    path = parts.path.rstrip("/") or "/"
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    ]
    query.sort()
    return urlunsplit((scheme, host, path, urlencode(query), ""))


def grade_source(url: str) -> str:
    """Classify a source as paper, official, blog or web."""
    host = (urlsplit(url).hostname or "").lower()

    if host in {"arxiv.org", "export.arxiv.org"} or host.endswith(".arxiv.org"):
        return KIND_PAPER
    for suffix in OFFICIAL_SUFFIXES:
        if host == suffix or host.endswith("." + suffix):
            return KIND_PAPER if suffix in PAPER_SUFFIXES else KIND_OFFICIAL
    for suffix in BLOG_SUFFIXES:
        if host == suffix or host.endswith("." + suffix):
            return KIND_BLOG
    return KIND_WEB


class EvidenceStore:
    """Ordered, deduplicated pool of numbered sources."""

    def __init__(self, max_sources: int = 8, max_chars: int = 6000) -> None:
        if max_sources < 1:
            raise ValueError("max_sources must be at least 1")
        self.max_sources = int(max_sources)
        self.max_chars = int(max_chars)
        self._items: list[Evidence] = []
        self._by_key: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._items)

    @property
    def is_full(self) -> bool:
        return len(self._items) >= self.max_sources

    def add(self, url: str, title: str = "", text: str = "") -> Evidence | None:
        """Add a source. Returns the new Evidence, or None if duplicate/full."""
        if not url or not url.strip():
            return None

        key = normalize_url(url)
        if key in self._by_key:
            return None
        if self.is_full:
            return None

        truncated = (text or "")[: self.max_chars]
        if not truncated.strip():
            # A source with no text cannot support any claim.
            return None

        evidence = Evidence(
            id=len(self._items) + 1,
            url=url.strip(),
            title=(title or "").strip(),
            kind=grade_source(url),
            text=truncated,
        )
        self._items.append(evidence)
        self._by_key[key] = evidence.id
        return evidence

    def items(self) -> list[Evidence]:
        return list(self._items)

    def get(self, evidence_id: int) -> Evidence | None:
        if 1 <= evidence_id <= len(self._items):
            return self._items[evidence_id - 1]
        return None

    def urls(self) -> list[str]:
        return [item.url for item in self._items]

    def render(self) -> str:
        """Render every source for a prompt, with its number and grade."""
        if not self._items:
            return "(no sources collected)"
        blocks = [f"{item.header()}\n{item.text}" for item in self._items]
        return "\n\n---\n\n".join(blocks)
