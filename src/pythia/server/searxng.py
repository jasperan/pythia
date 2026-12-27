"""SearXNG client — free, unlimited web search."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

import httpx

logger = logging.getLogger(__name__)

# Engines answer long questions with whatever shares a word or two. Over 24 questions, all 192 of
# their own results scored 0.35 or more, and 99% of results for the other questions 0.29 or less.
_MIN_RELEVANCE = 0.32
# With fewer than this left, the filter is likelier to be wrong than the engines, for example when
# the question and the web disagree on language.
_MIN_KEPT = 3

Similarity = Callable[[str, list[str]], list[float]]


@dataclass
class SearchResult:
    index: int
    title: str
    url: str
    snippet: str


class SearxngClient:
    """Async client for SearXNG JSON API."""

    def __init__(
        self,
        base_url: str,
        max_results: int = 8,
        categories: list[str] | None = None,
        similarity: Similarity | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.max_results = max_results
        self.categories = categories or ["general"]
        self.similarity = similarity
        self._client: httpx.AsyncClient | None = None
        # Engines that failed on the latest search, such as "brave (too many requests)"
        self.unresponsive: list[str] = []

    def _get_client(self) -> httpx.AsyncClient:
        """Lazy-init a reusable HTTP client with connection pooling."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=15.0)
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def search(self, query: str) -> list[SearchResult]:
        """Search SearXNG and return parsed results."""
        params = {
            "q": query,
            "format": "json",
            "categories": ",".join(self.categories),
        }
        client = self._get_client()
        resp = await client.get(f"{self.base_url}/search", params=params)
        resp.raise_for_status()
        data = resp.json()
        self.unresponsive = [
            f"{name} ({reason})" for name, reason, *_ in data.get("unresponsive_engines", [])
        ]
        return await self._drop_unrelated(query, self._parse_results(data))

    async def _drop_unrelated(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if self.similarity and len(results) > _MIN_KEPT:
            texts = [f"{r.title} {r.snippet}" for r in results]
            try:
                scores = await asyncio.to_thread(self.similarity, query, texts)
            except Exception as e:
                logger.warning("Could not rate search results: %s", e)
            else:
                kept = [r for r, s in zip(results, scores, strict=True) if s >= _MIN_RELEVANCE]
                if len(kept) >= _MIN_KEPT:
                    results = kept
        return [replace(r, index=i) for i, r in enumerate(results[: self.max_results], start=1)]

    def _parse_results(self, data: dict) -> list[SearchResult]:
        """Parse SearXNG JSON response into SearchResult objects."""
        raw = data.get("results", [])
        seen_urls: set[str] = set()
        results: list[SearchResult] = []
        for item in raw:
            url = item.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                SearchResult(
                    index=len(results) + 1,
                    title=item.get("title", ""),
                    url=url,
                    snippet=item.get("content", ""),
                )
            )
            if len(results) >= 2 * self.max_results:
                break
        return results

    async def health(self) -> bool:
        """Check if SearXNG is reachable."""
        try:
            client = self._get_client()
            resp = await client.get(self.base_url)
            return resp.status_code == 200
        except Exception:
            return False
