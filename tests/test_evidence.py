"""Tests for the evidence store: dedupe, grading, numbering, truncation."""

from __future__ import annotations

import pytest

from deepscope.evidence import EvidenceStore, grade_source, normalize_url


@pytest.mark.parametrize(
    "a,b",
    [
        ("https://ex.com/a", "https://ex.com/a/"),
        ("https://EX.com/A", "https://ex.com/A"),
        ("https://ex.com/a#section", "https://ex.com/a"),
        ("https://ex.com/a?utm_source=x", "https://ex.com/a"),
        ("https://ex.com/a?b=2&a=1", "https://ex.com/a?a=1&b=2"),
        ("https://ex.com:443/a", "https://ex.com/a"),
        ("http://ex.com:80/a", "http://ex.com/a"),
    ],
)
def test_normalize_collapses_equivalent_urls(a: str, b: str) -> None:
    assert normalize_url(a) == normalize_url(b)


def test_normalize_keeps_distinct_paths() -> None:
    assert normalize_url("https://ex.com/a") != normalize_url("https://ex.com/b")


def test_normalize_keeps_non_tracking_query() -> None:
    assert normalize_url("https://ex.com/a?page=2") == "https://ex.com/a?page=2"


@pytest.mark.parametrize(
    "url,kind",
    [
        ("https://arxiv.org/abs/2401.00001", "paper"),
        ("https://github.com/huggingface/smolagents", "official"),
        ("https://docs.python.org/3/", "official"),
        ("https://zhuanlan.zhihu.com/p/1", "blog"),
        ("https://blog.example.org/post", "web"),
    ],
)
def test_grades(url: str, kind: str) -> None:
    assert grade_source(url) == kind


def test_store_numbers_in_insertion_order() -> None:
    store = EvidenceStore()
    first = store.add("https://a.example/", "A", "text a")
    second = store.add("https://b.example/", "B", "text b")
    assert first is not None and second is not None
    assert first.id == 1 and second.id == 2
    assert [e.id for e in store.items()] == [1, 2]


def test_duplicate_is_rejected_but_first_number_kept() -> None:
    store = EvidenceStore()
    store.add("https://a.example/x?utm_source=q", "A", "text")
    assert store.add("https://a.example/x", "A again", "other text") is None
    assert len(store) == 1
    assert store.get(1) is not None


def test_empty_text_is_not_a_source() -> None:
    store = EvidenceStore()
    assert store.add("https://a.example/", "A", "   ") is None
    assert len(store) == 0


def test_empty_url_is_rejected() -> None:
    store = EvidenceStore()
    assert store.add("", "A", "text") is None


def test_max_sources_is_enforced() -> None:
    store = EvidenceStore(max_sources=2)
    store.add("https://a.example/", "A", "t")
    store.add("https://b.example/", "B", "t")
    assert store.is_full is True
    assert store.add("https://c.example/", "C", "t") is None
    assert len(store) == 2


def test_text_is_truncated_to_budget() -> None:
    store = EvidenceStore(max_chars=10)
    evidence = store.add("https://a.example/", "A", "x" * 100)
    assert evidence is not None
    assert len(evidence.text) == 10


def test_get_out_of_range_returns_none() -> None:
    store = EvidenceStore()
    store.add("https://a.example/", "A", "t")
    assert store.get(0) is None
    assert store.get(2) is None
    assert store.get(1) is not None


def test_render_is_readable_and_numbered() -> None:
    store = EvidenceStore()
    store.add("https://a.example/", "Title A", "body a")
    store.add("https://b.example/", "Title B", "body b")
    rendered = store.render()
    assert "[1] Title A" in rendered
    assert "[2] Title B" in rendered
    assert "https://a.example/" in rendered


def test_render_when_empty() -> None:
    assert EvidenceStore().render() == "(no sources collected)"
