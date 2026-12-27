"""Tests for scraper module."""

import socket
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from curl_cffi import CurlOpt

from pythia.scraper import (
    ScrapedContent,
    _scrape_one_sync,
    scrape_urls,
    select_passages,
)


def test_scraped_content_dataclass():
    sc = ScrapedContent(url="https://example.com", content="Hello", success=True)
    assert sc.url == "https://example.com"
    assert sc.content == "Hello"
    assert sc.success is True


def test_scraped_content_failure():
    sc = ScrapedContent(url="https://example.com", content="", success=False, error="timeout")
    assert sc.success is False
    assert sc.error == "timeout"


@pytest.mark.asyncio
async def test_scrape_urls_uses_scrapling_content():
    urls_snippets = [
        ("https://example.com/1", "snippet 1"),
        ("https://example.com/2", "snippet 2"),
    ]
    fake_results = [
        ScrapedContent(url="https://example.com/1", content="full content 1", success=True),
        ScrapedContent(url="https://example.com/2", content="full content 2", success=True),
    ]

    with patch("pythia.scraper._scrape_one_sync", side_effect=fake_results):
        results = await scrape_urls(urls_snippets)

    assert len(results) == 2
    assert results[0].content == "full content 1"
    assert results[0].success is True
    assert results[1].content == "full content 2"
    assert results[1].success is True


@pytest.mark.asyncio
async def test_scrape_urls_falls_back_on_fetch_error():
    urls_snippets = [
        ("https://example.com/1", "snippet 1"),
    ]

    fake_result = ScrapedContent(
        url="https://example.com/1",
        content="snippet 1",
        success=False,
        error="boom",
    )

    with patch("pythia.scraper._scrape_one_sync", return_value=fake_result):
        results = await scrape_urls(urls_snippets)

    assert len(results) == 1
    assert results[0].content == "snippet 1"
    assert results[0].success is False
    assert results[0].error == "boom"


PUBLIC = "93.184.216.34"
PAGE = f"<html><body><nav>Menu</nav><p>{'A sentence from the page. ' * 5}</p></body></html>"


class Web:
    """Stands in for name resolution and for curl, and keeps every request."""

    def __init__(self):
        self.hosts = {"site.example": [PUBLIC], "inside.example": ["10.0.0.5"]}
        self.replies = {}
        self.requests = []

    def resolve(self, host, *_, **__):
        if host not in self.hosts:
            raise socket.gaierror("no such host")
        return [(None, None, None, "", (address, 0)) for address in self.hosts[host]]

    def get(self, url, **options):
        self.requests.append((url, options))
        reply = {"status_code": 200, "headers": {}, "content": PAGE.encode(), "charset": "utf-8"}
        return SimpleNamespace(url=url, **reply | self.replies.get(url, {}))


@pytest.fixture
def web(monkeypatch):
    web = Web()
    monkeypatch.setattr("pythia.scraper.socket.getaddrinfo", web.resolve)
    monkeypatch.setattr("pythia.scraper.requests.get", web.get)
    return web


def test_a_page_is_read_without_its_menu(web):
    page = _scrape_one_sync("https://site.example/a", "snippet")
    assert page.success
    assert page.content.startswith("A sentence from the page.")


def test_the_connection_is_pinned_to_the_address_that_was_checked(web):
    """Otherwise a name could resolve to a public address for the check and a private one after."""
    _scrape_one_sync("https://site.example/a", "snippet")
    options = web.requests[0][1]
    assert options["curl_options"][CurlOpt.RESOLVE] == [f"site.example:443:{PUBLIC}"]
    assert options["allow_redirects"] is False


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://[::1]/admin",
        "http://169.254.169.254/latest/meta-data",
        "http://localhost/admin",
        "http://inside.example/admin",
        "http://mixed.example/",
        "https://unresolvable.example",
        "file:///etc/passwd",
    ],
)
def test_private_and_unknown_addresses_are_never_contacted(web, url):
    web.hosts |= {
        "127.0.0.1": ["127.0.0.1"],
        "::1": ["::1"],
        "169.254.169.254": ["169.254.169.254"],
        "localhost": ["127.0.0.1"],
        "mixed.example": [PUBLIC, "192.168.1.1"],
    }
    page = _scrape_one_sync(url, "snippet")
    assert (page.success, page.content) == (False, "snippet")
    assert "non-public" in page.error
    assert web.requests == []


def test_a_redirect_to_another_public_page_is_followed(web):
    web.replies["https://site.example/old"] = {"status_code": 301, "headers": {"location": "/new"}}
    assert _scrape_one_sync("https://site.example/old", "snippet").success
    assert [url for url, _ in web.requests] == [
        "https://site.example/old",
        "https://site.example/new",
    ]


def test_a_redirect_to_a_private_address_is_not_followed(web):
    web.replies["https://site.example/a"] = {
        "status_code": 302,
        "headers": {"location": "http://inside.example/admin"},
    }
    page = _scrape_one_sync("https://site.example/a", "snippet")
    assert "non-public" in page.error
    assert len(web.requests) == 1


def test_endless_redirects_stop(web):
    web.replies["https://site.example/a"] = {"status_code": 302, "headers": {"location": "/a"}}
    assert _scrape_one_sync("https://site.example/a", "snippet").error == "too many redirects"


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ({"status_code": 403}, "HTTP 403"),
        ({"status_code": 503}, "HTTP 503"),
        ({"headers": {"content-type": "application/pdf"}}, "not a web page"),
        ({"content": b"<p>Loading</p>"}, "insufficient content"),
        ({"content": b""}, "empty page"),
    ],
)
def test_what_is_not_the_article_is_not_used(web, reply, error):
    web.replies["https://site.example/a"] = reply
    page = _scrape_one_sync("https://site.example/a", "snippet")
    assert (page.success, page.content) == (False, "snippet")
    assert error in page.error


def test_select_passages_keeps_what_answers_the_question():
    page = "\n\n".join(
        [f"Paragraph {i} about gardening and the weather in spring." for i in range(200)]
        + ["The Antikythera wreck was found by sponge divers in 1901."]
    )
    chosen = select_passages(page, "When was the Antikythera wreck found?", 1000)
    assert "sponge divers in 1901" in chosen
    assert len(chosen) <= 1000


async def test_slow_pages_do_not_hold_up_the_rest(monkeypatch):
    def scrape(url, snippet):
        time.sleep(0.5 if "slow" in url else 0)
        return ScrapedContent(url=url, content="page", success=True)

    monkeypatch.setattr("pythia.scraper._scrape_one_sync", scrape)
    pages = await scrape_urls([("slow", "snippet"), ("fast", "s")], budget_seconds=0.1)
    assert [(p.content, p.success) for p in pages] == [("snippet", False), ("page", True)]
