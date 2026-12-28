"""Reading web pages: public addresses only, bounded in time and size, never through a browser."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from curl_cffi import CurlOpt, requests
from scrapling.parser import Selector

logger = logging.getLogger(__name__)

_MAX_REDIRECTS = 5
_MAX_PAGE_BYTES = 5_000_000
_MAX_PAGE_CHARS = 60_000
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _fetch_public(url: str) -> requests.Response:
    """Fetch ``url`` without ever connecting to a private address.

    Every hop of a redirect is checked before it is followed. The connection goes to the very
    addresses that were checked, so a name that resolves differently a moment later gains nothing.
    """
    for _ in range(_MAX_REDIRECTS + 1):
        addresses = _public_addresses(url)
        if not addresses:
            raise ValueError(f"blocked non-public URL: {url}")
        parsed = urlparse(url)
        pinned = ",".join(f"[{a}]" if ":" in a else a for a in addresses)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        response = requests.get(
            url,
            # Many sites turn away clients whose TLS handshake is not a browser's
            impersonate="chrome",
            timeout=10,
            allow_redirects=False,
            curl_options={
                CurlOpt.RESOLVE: [f"{parsed.hostname}:{port}:{pinned}"],
                CurlOpt.MAXFILESIZE_LARGE: _MAX_PAGE_BYTES,
            },
        )
        location = response.headers.get("location")
        if response.status_code not in _REDIRECT_STATUSES or not location:
            return response
        url = urljoin(url, location)
    raise ValueError("too many redirects")


@dataclass
class ScrapedContent:
    url: str
    content: str
    success: bool
    error: str = ""


def _page_text(response: requests.Response) -> str:
    """The text of a page. Raises ValueError if the response is not the page that was asked for."""
    if response.status_code >= 400:
        # The body is an error message or a CAPTCHA, not the article
        raise ValueError(f"HTTP {response.status_code}")
    kind = response.headers.get("content-type") or "text/html"
    if not kind.startswith(("text/", "application/xhtml")):
        raise ValueError(f"not a web page: {kind}")
    if not response.content:
        raise ValueError("empty page")
    page = Selector(content=response.content, url=response.url, encoding=response.charset)
    text = page.get_all_text(ignore_tags=("script", "style", "nav", "footer", "header")).strip()
    if len(text) < 50:
        raise ValueError("insufficient content")
    return text[:_MAX_PAGE_CHARS]


def _scrape_one_sync(url: str, fallback_snippet: str) -> ScrapedContent:
    """Read one page. Falls back to the search snippet."""
    try:
        return ScrapedContent(url=url, content=_page_text(_fetch_public(url)), success=True)
    except Exception as e:
        logger.debug("Could not read %s: %s", url, e)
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


def _public_addresses(url: str) -> list[str]:
    """The addresses of an HTTP(S) URL's host, or nothing if any of them is not public."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return []
    try:
        found = socket.getaddrinfo(parsed.hostname, None, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(str(sockaddr[0]) for *_, sockaddr in found))
        public = all(ipaddress.ip_address(address).is_global for address in addresses)
    except (OSError, ValueError):
        return []
    return addresses if public else []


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
