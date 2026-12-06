"""Free-tier live web/encyclopedia search adapters using HTTPX (no paid API keys required)."""

from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup

from app.schemas import SearchHit
from app.utils.url_norm import canonicalize_url


async def search_duckduckgo_html(
    query: str, max_results: int = 4, timeout_seconds: float = 12.0
) -> list[SearchHit]:
    """Query DuckDuckGo's lightweight HTML endpoint and extract clean snippets."""
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; HomioAgentResearchBot/1.0)"
    }
    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
        resp = await client.get(url, headers=headers)
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    hits: list[SearchHit] = []
    for result in soup.select(".result"):
        link = result.select_one("a.result__a")
        snippet_el = result.select_one(".result__snippet")
        if not link:
            continue
        href = (link.get("href") or "").strip()
        if not href.startswith(("http://", "https://")):
            continue
        title = " ".join(link.get_text(" ", strip=True).split())
        snippet = (
            " ".join(snippet_el.get_text(" ", strip=True).split())
            if snippet_el
            else title
        )
        try:
            canon = canonicalize_url(href)
        except ValueError:
            continue
        hits.append(
            SearchHit(
                title=title or canon,
                url=href,
                canonical_url=canon,
                snippet=snippet,
                quote=snippet,
            )
        )
        if len(hits) >= max_results:
            break
    return hits


async def search_wikipedia_api(
    query: str, max_results: int = 4, timeout_seconds: float = 12.0
) -> list[SearchHit]:
    """Fallback free search against Wikipedia MediaWiki search API."""
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max_results,
        "format": "json",
        "utf8": 1,
    }
    headers = {"User-Agent": "HomioAgentResearchBot/1.0"}
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php", params=params, headers=headers
        )
        resp.raise_for_status()
        payload = resp.json()

    hits: list[SearchHit] = []
    for item in payload.get("query", {}).get("search", [])[:max_results]:
        title = item.get("title", "Wikipedia Article")
        raw_snippet = BeautifulSoup(item.get("snippet", ""), "html.parser").get_text(
            " ", strip=True
        )
        raw_url = f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
        hits.append(
            SearchHit(
                title=title,
                url=raw_url,
                canonical_url=canonicalize_url(raw_url),
                snippet=raw_snippet,
                quote=raw_snippet,
            )
        )
    return hits


async def fetch_live_search(
    query: str,
    provider: str = "duckduckgo",
    max_results: int = 4,
    timeout_seconds: float = 12.0,
) -> list[SearchHit]:
    """Execute live search with graceful fallback to Wikipedia API if DuckDuckGo blocks or returns empty."""
    if provider == "wikipedia":
        return await search_wikipedia_api(query, max_results, timeout_seconds)
    try:
        hits = await search_duckduckgo_html(query, max_results, timeout_seconds)
        if hits:
            return hits
    except httpx.HTTPError:
        pass
    return await search_wikipedia_api(query, max_results, timeout_seconds)
