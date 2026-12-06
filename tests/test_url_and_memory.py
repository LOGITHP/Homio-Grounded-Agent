"""Unit tests for canonical URL normalization and SharedMemory quote deduplication."""

import pytest

from app.memory.shared_memory import SharedMemory
from app.utils.url_norm import canonicalize_url


def test_canonicalize_url_normalizes_scheme_www_tracking_and_fragments() -> None:
    u1 = "http://WWW.Example.COM/docs/policy/?utm_source=x&b=2&a=1&fbclid=abc#section-2"
    u2 = "https://example.com/docs/policy?a=1&b=2&gclid=999"
    assert canonicalize_url(u1) == "https://example.com/docs/policy?a=1&b=2"
    assert canonicalize_url(u1) == canonicalize_url(u2)


def test_canonicalize_url_rejects_invalid_scheme() -> None:
    with pytest.raises(ValueError):
        canonicalize_url("ftp://example.com/file.txt")


def test_shared_memory_deduplicates_url_variants_and_quotes() -> None:
    memory = SharedMemory()

    rec1, dup1 = memory.add_quote(
        "http://www.artificialintelligenceact.eu/article/53/?utm_source=a",
        "Article 53 requires providers of general-purpose AI models to maintain technical documentation.",
        title="Article 53",
    )
    assert rec1.source_id == "S1"
    assert dup1 is False

    # Same canonical URL with different tracking params & exact normalized duplicate quote
    rec2, dup2 = memory.add_quote(
        "https://artificialintelligenceact.eu/article/53#top",
        "  Article 53 requires providers of general-purpose AI models to maintain technical documentation.  ",
    )
    assert rec2.source_id == "S1"
    assert dup2 is True

    # Near-duplicate quote on same canonical source
    rec3, dup3 = memory.add_quote(
        "https://artificialintelligenceact.eu/article/53?ref=nav",
        "Article 53 requires providers of general-purpose AI models to maintain technical documentation and records.",
    )
    assert rec3.source_id == "S1"
    assert dup3 is True

    # Distinct quote on same source should be kept
    rec4, dup4 = memory.add_quote(
        "https://artificialintelligenceact.eu/article/53",
        "Open-source GPAI models without systemic risk receive narrow documentation exemptions.",
    )
    assert rec4.source_id == "S1"
    assert dup4 is False
    assert len(rec4.quotes) == 2

    stats = memory.stats()
    assert stats.canonical_sources == 1
    assert stats.urls_deduplicated == 3
    assert stats.unique_quotes == 2
    assert stats.quotes_deduplicated == 2
