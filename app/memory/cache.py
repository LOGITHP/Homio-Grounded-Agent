"""Deduplicated result cache for metered tool calls."""

import re
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


def normalize_cache_key(tool_name: str, key: str) -> str:
    """Normalize tool name and query/URL key for deterministic cache lookups."""
    compact = re.sub(r"\s+", " ", key.strip().lower())
    return f"{tool_name.strip().lower()}::{compact}"


class DeduplicatedResultCache(Generic[T]):
    """Thread-safe in-memory result cache with hit/miss telemetry."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._store: dict[str, T] = {}
        self.hits = 0
        self.misses = 0

    def get(self, tool_name: str, key: str) -> tuple[bool, T | None]:
        """Look up a cached tool result and update hit/miss counters."""
        norm_key = normalize_cache_key(tool_name, key)
        with self._lock:
            if norm_key in self._store:
                self.hits += 1
                return True, self._store[norm_key]
            self.misses += 1
            return False, None

    def set(self, tool_name: str, key: str, value: T) -> None:
        """Store a result under its normalized cache key."""
        norm_key = normalize_cache_key(tool_name, key)
        with self._lock:
            self._store[norm_key] = value

    @property
    def total_lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        total = self.total_lookups
        if total == 0:
            return 0.0
        return round(self.hits / total, 4)

    def clear(self) -> None:
        """Reset cache entries and metrics."""
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0
