"""Metered and cached tool layer wrapping search/retrieval with validation and budgets."""

from typing import Literal

from app.memory.budget import BudgetManager
from app.memory.cache import DeduplicatedResultCache
from app.memory.shared_memory import SharedMemory
from app.schemas import SearchHit, SearchToolArgs
from app.tools.search_demo import search_demo_corpus
from app.tools.search_live import fetch_live_search


class MeteredToolLayer:
    """Provides validated, budgeted, cached, and canonicalized evidence retrieval."""

    def __init__(
        self,
        budget: BudgetManager,
        cache: DeduplicatedResultCache[list[SearchHit]],
        memory: SharedMemory,
        mode: Literal["demo", "live"] = "demo",
        search_provider: Literal["duckduckgo", "wikipedia"] = "duckduckgo",
        timeout_seconds: float = 12.0,
    ) -> None:
        self.budget = budget
        self.cache = cache
        self.memory = memory
        self.mode = mode
        self.search_provider = search_provider
        self.timeout_seconds = timeout_seconds
        self.tool_calls_executed = 0

    async def search(
        self,
        agent_id: str,
        query: str,
        max_results: int = 4,
        role: str = "researcher",
    ) -> tuple[list[SearchHit], bool]:
        """Validate args, enforce call budget, check cache, execute search, and normalize URLs.

        Returns (hits, cache_hit).
        """
        validated = SearchToolArgs(query=query, max_results=max_results)
        self.budget.charge_tool_call(agent_id=agent_id, role=role)
        self.tool_calls_executed += 1

        cache_key = f"{self.mode}:{validated.max_results}:{validated.query}"
        is_hit, cached = self.cache.get("search", cache_key)
        if is_hit and cached is not None:
            hits_copy = [h.model_copy(update={"from_cache": True}) for h in cached]
            for h in hits_copy:
                self.memory.register_source(h.url, title=h.title)
            return hits_copy, True

        if self.mode == "demo":
            results = search_demo_corpus(
                validated.query, max_results=validated.max_results
            )
        else:
            results = await fetch_live_search(
                validated.query,
                provider=self.search_provider,
                max_results=validated.max_results,
                timeout_seconds=self.timeout_seconds,
            )

        for hit in results:
            self.memory.register_source(hit.url, title=hit.title)

        self.cache.set("search", cache_key, [r.model_copy() for r in results])
        return results, False
