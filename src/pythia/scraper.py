"""Deep scraping via Scrapling with per-URL fallback."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from scrapling.fetchers import Fetcher

logger = logging.getLogger(__name__)

_MAX_REDIRECTS = 5
_MAX_PAGE_CHARS = 60_000
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _fetch_public(url: str, *, max_redirects: int = _MAX_REDIRECTS) -> tuple[object, str]:
    """Fetch ``url``, validating every redirect hop before it is followed.

    ``_is_public_http_url`` can only vet the URL it is handed, so letting the fetcher follow
    redirects internally gave a public host a way to reach a private address: the redirect target
    was never checked. Redirects are therefore followed one hop at a time here, and each Location is
    passed through the same predicate before another request is made.

    Returns the response and the URL that produced it.
    """
    current = url
    for _ in range(max_redirects + 1):
        page = Fetcher.get(current, timeout=10, follow_redirects=False)
        if getattr(page, "status", 200) not in _REDIRECT_STATUSES:
            return page, current
        headers = getattr(page, "headers", None) or {}
        location = headers.get("location") or headers.get("Location")
        if not location:
            return page, current
        next_url = urljoin(current, location)
        if not _is_public_http_url(next_url):
            raise ValueError(f"blocked redirect to non-public URL: {next_url}")
        current = next_url
    raise ValueError(f"too many redirects from {url}")


@dataclass
class ScrapedContent:
    url: str
    content: str
    success: bool
    error: str = ""


def _unreadable(page: object) -> str:
    """Why a response is not the page that was asked for, or an empty string if it is."""
    status = getattr(page, "status", 200)
    if status >= 400:
        # The body is an error message or a CAPTCHA, not the article
        return f"HTTP {status}"
    headers = getattr(page, "headers", None) or {}
    kind = headers.get("content-type") or headers.get("Content-Type") or "text/html"
    return "" if kind.startswith(("text/", "application/xhtml")) else f"not a web page: {kind}"


def _scrape_one_sync(url: str, fallback_snippet: str) -> ScrapedContent:
    """Scrape a single URL synchronously. Returns fallback on failure."""
    if not _is_public_http_url(url):
        return ScrapedContent(
            url=url,
            content=fallback_snippet,
            success=False,
            error="blocked non-public URL",
        )

    try:
        page, _final_url = _fetch_public(url)
        if problem := _unreadable(page):
            return ScrapedContent(url=url, content=fallback_snippet, success=False, error=problem)
        text = page.get_all_text(ignore_tags=("script", "style", "nav", "footer", "header"))
        if not text or len(text.strip()) < 50:
            return ScrapedContent(
                url=url, content=fallback_snippet, success=False, error="insufficient content"
            )
        content = text.strip()[:_MAX_PAGE_CHARS]
        return ScrapedContent(url=url, content=content, success=True)
    except Exception as e:
        logger.debug(f"Scrape failed for {url}: {e}")
        return ScrapedContent(url=url, content=fallback_snippet, success=False, error=str(e))


def select_passages(text: str, question: str, budget: int) -> str:
    """Return the parts of a page most relevant to ``question``, in page order.

    The start of a page is mostly menus, cookie notices and introductions, so cutting at a length
    tends to keep those and drop the answer.
    """
    if len(text) <= budget:
        return text
    passages: list[str] = []
    for line in filter(None, map(str.strip, text.splitlines())):
        if passages and len(passages[-1]) + len(line) < 400:
            passages[-1] += f"\n{line}"
            continue
        passages.append("")
        for sentence in re.split(r"(?<=[.!?。])\s+", line):
            if passages[-1] and len(passages[-1]) + len(sentence) > 800:
                passages.append("")
            passages[-1] = f"{passages[-1]} {sentence}".lstrip()

    wanted = {w for w in re.findall(r"\w{3,}", question.lower())}
    seen_in = {w: sum(w in p.lower() for p in passages) for w in wanted}

    def score(index: int) -> float:
        lowered = passages[index].lower()
        # A word that is on every line of the page says nothing about this passage.
        relevance = sum(1 / seen_in[w] ** 0.5 for w in wanted if w in lowered)
        prose = min(passages[index].count(" ") / 40, 1.0)
        return relevance * prose

    chosen: list[int] = []
    used = 0
    for index in sorted(range(len(passages)), key=score, reverse=True):
        if used + len(passages[index]) > budget:
            continue
        chosen.append(index)
        used += len(passages[index]) + 1
    return "\n".join(passages[i] for i in sorted(chosen))[:budget]


def _is_public_http_url(url: str) -> bool:
    """Return True for HTTP(S) URLs that do not resolve to local/private addresses."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False

    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return False

    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is not None:
        return literal.is_global

    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False

    for *_, sockaddr in infos:
        try:
            address = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if not address.is_global:
            return False
    return True


async def scrape_urls(
    urls_snippets: list[tuple[str, str]],
    max_concurrent: int = 3,
    budget_seconds: float | None = None,
) -> list[ScrapedContent]:
    """Scrape multiple URLs concurrently, falling back to snippets on scrape failure.

    Pages that have not arrived within ``budget_seconds`` count as failed.
    """
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(max_concurrent)

    async def _scrape_with_sem(url: str, snippet: str) -> ScrapedContent:
        async with sem:
            return await loop.run_in_executor(None, _scrape_one_sync, url, snippet)

    if not urls_snippets:
        return []
    tasks = [asyncio.create_task(_scrape_with_sem(*pair)) for pair in urls_snippets]
    _, late = await asyncio.wait(tasks, timeout=budget_seconds)
    for task in late:
        task.cancel()
    return [
        ScrapedContent(url=url, content=snippet, success=False) if task in late else task.result()
        for task, (url, snippet) in zip(tasks, urls_snippets, strict=True)
    ]
