"""SearXNG client — free, unlimited web search."""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

# Engines answer questions with whatever shares a word or two, down to dictionary entries for "does".
# Over 24 questions, all 192 of their own results scored 0.35 or more, and 99% of results for the
# other questions 0.29 or less. Spanish, German, French, Greek, Japanese, Russian and Chinese
# questions scored 0.32 or more with results in their language.
_MIN_RELEVANCE = 0.3
# The best result for each of those questions scored 0.69 or more. When not even the best one is close,
# the rest are lucky words.
_MIN_BEST = 0.5
_TOP_BONUS = 0.15
# Engines return up to this many between them.
_MAX_CANDIDATES = 60
# With fewer results than this, ask again with the key words alone.
_ENOUGH = 3
_FILLER = frozenset(
    "a an the of to in on at for from and or is are was were be been do does did has have had can "
    "could should would will what which who whom whose when where why how much many i you we they "
    "it its me my your actually really exactly there that this these those".split()
)

Similarity = Callable[[str, list[str]], list[float]]


@dataclass
class SearchResult:
    index: int
    title: str
    url: str
    snippet: str


def _scripts(text: str) -> set[str]:
    """Writing systems that make up a good part of the text, such as LATIN or CJK."""
    letters = Counter(unicodedata.name(c, "?").split()[0] for c in text if c.isalpha())
    return {script for script, n in letters.items() if n >= 0.25 * letters.total()}


def _same_page(url: str, title: str) -> tuple[str, str]:
    """Equal for one page in several versions or languages, as documentation sites tend to have.

    Short titles say too little to go by, so those stay apart.
    """
    name = re.split(r"\s[-|—–:]\s", title, maxsplit=1)[0].lower()
    name = re.sub(r"[^\w.]+", " ", name)
    return urlsplit(url).netloc, name if len(name) >= 15 else url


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
        self._turn = asyncio.Lock()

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
        """The most relevant results, numbered from 1."""
        results = await self._relevant(query, await self._ask(query))
        if len(results) < _ENOUGH:
            words = re.findall(r"[^\s?!,;:\"()]+", query)
            keywords = " ".join(w for w in words if w.lower() not in _FILLER)
            if keywords and keywords != " ".join(words):
                known = {r.url for r in results}
                more = await self._relevant(query, await self._ask(keywords))
                results += [r for r in more if r.url not in known]
        return [replace(r, index=i) for i, r in enumerate(results[: self.max_results], start=1)]

    async def _ask(self, query: str) -> list[SearchResult]:
        params = {
            "q": query,
            "format": "json",
            "categories": ",".join(self.categories),
            # Detected from the query. Without it some engines answer in the server's language.
            "language": "auto",
        }
        client = self._get_client()
        # One at a time: bursts from one address are what makes search engines refuse it.
        async with self._turn:
            resp = await client.get(f"{self.base_url}/search", params=params)
        resp.raise_for_status()
        data = resp.json()
        self.unresponsive = [
            f"{name} ({reason.removeprefix('Suspended: ')})"
            for name, reason, *_ in data.get("unresponsive_engines", [])
        ]
        return self._parse_results(data)

    async def _relevant(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        """The results about the question, best first, in scripts the question uses or Latin."""
        known = _scripts(query) | {"LATIN"}
        texts = {r.url: f"{r.title} {r.snippet}" for r in results}
        results = [r for r in results if _scripts(texts[r.url]) <= known]
        if not self.similarity or not results:
            return results
        try:
            scores = await asyncio.to_thread(
                self.similarity, query, [texts[r.url] for r in results]
            )
        except Exception as e:
            logger.warning("Could not rate search results: %s", e)
            return results
        if max(scores) < _MIN_BEST:
            return []
        # Mostly by relevance. The engines' order counts for little: it is good at the very top and,
        # with some engines, arbitrary below.
        ranked = sorted(
            (-score - _TOP_BONUS / (place + 1), place)
            for place, score in enumerate(scores)
            if score >= _MIN_RELEVANCE
        )
        return [results[place] for _, place in ranked]

    def _parse_results(self, data: dict) -> list[SearchResult]:
        """Parse SearXNG JSON response into SearchResult objects."""
        raw = data.get("results", [])
        seen_urls: set[str] = set()
        seen_pages: set[tuple[str, str]] = set()
        results: list[SearchResult] = []
        for item in raw:
            url = item.get("url", "")
            page = _same_page(url, item.get("title") or "")
            if not url or url in seen_urls or page in seen_pages:
                continue
            seen_urls.add(url)
            seen_pages.add(page)
            results.append(
                SearchResult(
                    index=len(results) + 1,
                    title=item.get("title", ""),
                    url=url,
                    snippet=item.get("content", ""),
                )
            )
            if len(results) >= _MAX_CANDIDATES:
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
