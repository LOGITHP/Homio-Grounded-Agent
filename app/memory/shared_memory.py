"""Shared evidence memory with canonical URL registry and per-source quote deduplication."""

import re
from threading import Lock

from app.schemas import MemoryDedupStats, SourceRecord
from app.utils.text_similarity import jaccard_similarity, tokenize
from app.utils.url_norm import canonicalize_url


def _normalize_quote_for_dedup(quote: str) -> str:
    return re.sub(r"\s+", " ", quote.strip().lower())


class SharedMemory:
    """Shared evidence store across all worker agents, synthesizer, and auditor."""

    def __init__(self, quote_near_dup_threshold: float = 0.88) -> None:
        self._lock = Lock()
        self._quote_near_dup_threshold = quote_near_dup_threshold
        self._url_to_source_id: dict[str, str] = {}
        self._sources: dict[str, SourceRecord] = {}
        self._normalized_quotes: dict[str, set[str]] = {}
        self._counter = 0

        # Telemetry counters
        self.raw_urls_seen = 0
        self.raw_quotes_seen = 0
        self.quotes_deduplicated = 0

    def register_source(self, raw_url: str, title: str = "") -> SourceRecord:
        """Register a URL by its canonical form, returning its stable S# source record."""
        canonical = canonicalize_url(raw_url)
        with self._lock:
            self.raw_urls_seen += 1
            if canonical in self._url_to_source_id:
                sid = self._url_to_source_id[canonical]
                record = self._sources[sid]
                if raw_url not in record.raw_urls:
                    record.raw_urls.append(raw_url)
                if title and not record.title:
                    record.title = title
                return record.model_copy()

            self._counter += 1
            sid = f"S{self._counter}"
            record = SourceRecord(
                source_id=sid,
                canonical_url=canonical,
                title=title,
                raw_urls=[raw_url],
                quotes=[],
            )
            self._url_to_source_id[canonical] = sid
            self._sources[sid] = record
            self._normalized_quotes[sid] = set()
            return record.model_copy()

    def add_quote(
        self, raw_url: str, quote: str, title: str = ""
    ) -> tuple[SourceRecord, bool]:
        """Add a quote to a canonical source, deduplicating exact and near-duplicate quotes.

        Returns (SourceRecord, was_deduplicated).
        """
        cleaned_quote = " ".join(quote.strip().split())
        if not cleaned_quote:
            raise ValueError("Quote cannot be empty")

        canonical = canonicalize_url(raw_url)
        norm_quote = _normalize_quote_for_dedup(cleaned_quote)
        new_tokens = tokenize(cleaned_quote, remove_stopwords=True, stem=True)

        with self._lock:
            self.raw_urls_seen += 1
            self.raw_quotes_seen += 1

            if canonical in self._url_to_source_id:
                sid = self._url_to_source_id[canonical]
                record = self._sources[sid]
                if raw_url not in record.raw_urls:
                    record.raw_urls.append(raw_url)
                if title and not record.title:
                    record.title = title
            else:
                self._counter += 1
                sid = f"S{self._counter}"
                record = SourceRecord(
                    source_id=sid,
                    canonical_url=canonical,
                    title=title,
                    raw_urls=[raw_url],
                    quotes=[],
                )
                self._url_to_source_id[canonical] = sid
                self._sources[sid] = record
                self._normalized_quotes[sid] = set()

            # Check exact normalized match
            if norm_quote in self._normalized_quotes[sid]:
                self.quotes_deduplicated += 1
                return record.model_copy(), True

            # Check high-overlap near-duplicate within same source
            for existing in record.quotes:
                existing_tokens = tokenize(existing, remove_stopwords=True, stem=True)
                if new_tokens and existing_tokens:
                    sim = jaccard_similarity(new_tokens, existing_tokens)
                    if sim >= self._quote_near_dup_threshold:
                        self.quotes_deduplicated += 1
                        return record.model_copy(), True

            self._normalized_quotes[sid].add(norm_quote)
            record.quotes.append(cleaned_quote)
            return record.model_copy(), False

    def get_source(self, source_id: str) -> SourceRecord | None:
        """Fetch a source record by ID (e.g. 'S1')."""
        with self._lock:
            rec = self._sources.get(source_id.upper())
            return rec.model_copy() if rec else None

    def get_source_by_url(self, raw_url: str) -> SourceRecord | None:
        """Fetch a source record using any URL variant."""
        canonical = canonicalize_url(raw_url)
        with self._lock:
            sid = self._url_to_source_id.get(canonical)
            if not sid:
                return None
            return self._sources[sid].model_copy()

    def list_sources(self) -> list[SourceRecord]:
        """List all canonical sources in stable S1..Sn order."""
        with self._lock:
            return [rec.model_copy() for rec in self._sources.values()]

    def stats(self, tool_calls_total: int = 0, cache_hits: int = 0, cache_misses: int = 0) -> MemoryDedupStats:
        """Compute source and quote deduplication telemetry."""
        with self._lock:
            canonical_sources = len(self._sources)
            unique_quotes = sum(len(rec.quotes) for rec in self._sources.values())
            total_lookups = cache_hits + cache_misses
            hit_rate = round(cache_hits / total_lookups, 4) if total_lookups else 0.0
            return MemoryDedupStats(
                tool_calls_total=tool_calls_total,
                cache_hits=cache_hits,
                cache_misses=cache_misses,
                cache_hit_rate=hit_rate,
                raw_urls_seen=self.raw_urls_seen,
                canonical_sources=canonical_sources,
                urls_deduplicated=max(0, self.raw_urls_seen - canonical_sources),
                raw_quotes_seen=self.raw_quotes_seen,
                unique_quotes=unique_quotes,
                quotes_deduplicated=self.quotes_deduplicated,
            )
