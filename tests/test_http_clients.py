"""Tests for HTTP clients — Ollama and SearXNG with mocked httpx."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

import httpx

from pythia.server.ollama import OllamaClient
from pythia.server.searxng import SearxngClient


# --- OllamaClient ---


@pytest.mark.asyncio
async def test_ollama_generate_parses_response():
    """generate() should return content from Ollama chat response."""
    client = OllamaClient(base_url="http://localhost:11434", model="test-model")

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "message": {"content": "The answer is 42."},
        "done": True,
    }
    mock_response.is_error = False

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        result = await client.generate("system prompt", "user prompt")
        assert result == "The answer is 42."

        # Verify correct payload
        call_args = mock_http.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        assert payload["model"] == "test-model"
        assert payload["stream"] is False


@pytest.mark.asyncio
async def test_ollama_generate_json_mode():
    """json_mode should set format=json in payload."""
    client = OllamaClient(base_url="http://localhost:11434", model="test")

    mock_response = MagicMock()
    mock_response.json.return_value = {"message": {"content": '{"key": "value"}'}}
    mock_response.is_error = False

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        await client.generate("sys", "user", json_mode=True)
        payload = mock_http.post.call_args.kwargs.get("json") or mock_http.post.call_args[1].get(
            "json"
        )
        assert payload["format"] == "json"


@pytest.mark.asyncio
async def test_ollama_generate_model_override():
    """Model parameter should override default model."""
    client = OllamaClient(base_url="http://localhost:11434", model="default")

    mock_response = MagicMock()
    mock_response.json.return_value = {"message": {"content": "ok"}}
    mock_response.is_error = False

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        await client.generate("sys", "user", model="override-model")
        payload = mock_http.post.call_args.kwargs.get("json") or mock_http.post.call_args[1].get(
            "json"
        )
        assert payload["model"] == "override-model"


@pytest.mark.asyncio
async def test_ollama_generate_says_why_it_was_refused():
    client = OllamaClient(base_url="http://localhost:11434", model="test")
    refusal = httpx.Response(400, json={"error": "the prompt is too long"})
    client._get_client = lambda: AsyncMock(post=AsyncMock(return_value=refusal))
    with pytest.raises(RuntimeError, match="the prompt is too long"):
        await client.generate("sys", "user")


@pytest.mark.asyncio
async def test_ollama_health_ok():
    """health() should return True when Ollama responds 200."""
    client = OllamaClient(base_url="http://localhost:11434", model="test")

    mock_response = MagicMock()
    mock_response.status_code = 200

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(return_value=mock_response)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        assert await client.health() is True


@pytest.mark.asyncio
async def test_ollama_health_failure():
    """health() should return False on connection error."""
    client = OllamaClient(base_url="http://localhost:11434", model="test")

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(side_effect=httpx.ConnectError("refused"))
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        assert await client.health() is False


# --- SearxngClient ---


@pytest.mark.asyncio
async def test_searxng_search_http_call():
    """search() should call SearXNG with correct params and parse results."""
    client = SearxngClient(
        base_url="http://localhost:8889", max_results=5, categories=["general", "science"]
    )

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "results": [
            {"title": "Result 1", "url": "https://r1.com", "content": "snippet 1"},
            {"title": "Result 2", "url": "https://r2.com", "content": "snippet 2"},
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(return_value=mock_response)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        results = await client.search("test query")
        assert len(results) == 2
        assert results[0].title == "Result 1"

        call_args = mock_http.get.call_args
        params = call_args.kwargs.get("params") or call_args[1].get("params")
        assert params["q"] == "test query"
        assert params["format"] == "json"
        assert "general,science" in params["categories"]


@pytest.mark.asyncio
async def test_searxng_search_http_error():
    """search() should raise on HTTP errors."""
    client = SearxngClient(base_url="http://localhost:8889")

    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "503", request=MagicMock(), response=MagicMock()
    )

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(return_value=mock_response)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        with pytest.raises(httpx.HTTPStatusError):
            await client.search("test")


@pytest.mark.asyncio
async def test_searxng_health_ok():
    client = SearxngClient(base_url="http://localhost:8889")

    mock_response = MagicMock()
    mock_response.status_code = 200

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(return_value=mock_response)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        assert await client.health() is True


@pytest.mark.asyncio
async def test_searxng_health_failure():
    client = SearxngClient(base_url="http://localhost:8889")

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = AsyncMock()
        mock_http.get = AsyncMock(side_effect=httpx.ConnectError("refused"))
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = mock_http

        assert await client.health() is False


def _searxng(answers, similarity=None, **options):
    """A client whose engine knows the given titles per query, and the queries it was sent."""
    client = SearxngClient(base_url="http://x", similarity=similarity, **options)
    asked = []

    async def get(_url, params):
        asked.append(params["q"])
        titles = answers.get(params["q"], [])
        response = MagicMock()
        response.json.return_value = {
            "results": [{"title": t, "url": f"https://docs/{t}"} for t in titles]
        }
        return response

    client._client = AsyncMock(is_closed=False)
    client._client.get = get
    return client, asked


async def test_searxng_drops_unrelated_results():
    client, _ = _searxng(
        {"pruning tomatoes": ["tomato a", "cisco", "tomato b", "tomato c"]},
        similarity=lambda _, texts: [0.9 if "tomato" in t else 0.1 for t in texts],
    )
    results = await client.search("pruning tomatoes")
    assert [(r.index, r.title) for r in results] == [
        (1, "tomato a"),
        (2, "tomato b"),
        (3, "tomato c"),
    ]


async def test_searxng_ranks_by_relevance_before_the_engines_order():
    scores = {"tag page": 0.6, "homepage": 0.5, "the article": 0.84, "a forum": 0.6}
    client, _ = _searxng(
        {"q": list(scores)}, similarity=lambda _, texts: [scores[t.strip()] for t in texts]
    )
    titles = [r.title for r in await client.search("q")]
    assert titles == ["the article", "tag page", "a forum", "homepage"]


async def test_searxng_asks_again_with_key_words_when_little_is_relevant():
    client, asked = _searxng(
        {
            "How does Rust prevent data races?": ["does: definition", "Rust and races"],
            "Rust prevent data races": ["Rust and races", "Ownership in Rust"],
        },
        similarity=lambda _, texts: [0.9 if "Rust" in t else 0.1 for t in texts],
    )
    results = await client.search("How does Rust prevent data races?")
    assert [(r.index, r.title) for r in results] == [
        (1, "Rust and races"),
        (2, "Ownership in Rust"),
    ]
    assert len(asked) == 2


async def test_searxng_drops_other_versions_and_scripts_of_a_page():
    titles = [
        "What's New In Python 3.12 — Python 3.12.16 documentation",
        "What’s New In Python 3.12 — Python 3.13.7 documentation",
        "Python 3.12 有什么新变化 — Python 3.12.10 文档",
        "Python 3.12 is out",
    ]
    client, _ = _searxng({"python 3.12 news": titles, "新变化": titles})
    assert [r.title for r in await client.search("python 3.12 news")] == [titles[0], titles[3]]
    assert [r.title for r in await client.search("新变化")] == [titles[0], titles[2], titles[3]]


async def test_searxng_returns_no_more_than_asked_for():
    client, _ = _searxng({"q": ["a", "b", "c", "d"]}, max_results=3)
    assert [r.title for r in await client.search("q")] == ["a", "b", "c"]


async def test_ollama_failures_say_what_to_do():
    client = OllamaClient(base_url="http://ollama:1", model="m")
    client._client = AsyncMock(is_closed=False)
    for failure, message in (
        (httpx.ConnectError("refused"), "not running at http://ollama:1"),
        (httpx.ReadTimeout(""), "did not answer within"),
    ):
        client._client.post = AsyncMock(side_effect=failure)
        with pytest.raises(RuntimeError, match=message):
            await client.generate("s", "u")


async def test_a_model_stuck_in_a_loop_gets_a_second_try():
    client = OllamaClient(base_url="http://localhost:11434", model="test")
    stuck = httpx.Response(400, json={"error": "prediction aborted, token repeat limit reached"})
    answer = httpx.Response(200, json={"message": {"content": "{}"}})
    post = AsyncMock(side_effect=[stuck, answer])
    client._get_client = lambda: AsyncMock(post=post)
    assert await client.generate("sys", "user", json_mode=True) == "{}"
    assert post.call_args.kwargs["json"]["options"]["temperature"] > 0


async def test_warming_up_reports_a_missing_model():
    client = OllamaClient(base_url="http://localhost:11434", model="absent")
    missing = httpx.Response(404, json={"error": "model not found"})
    client._get_client = lambda: AsyncMock(post=AsyncMock(return_value=missing))
    with pytest.raises(RuntimeError, match="ollama pull absent"):
        await client.warm_up()
