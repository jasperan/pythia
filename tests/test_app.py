"""Tests for FastAPI application endpoints."""

import re

import oracledb
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from fastapi import HTTPException
from fastapi.testclient import TestClient

from pythia.config import PythiaConfig
from pythia.server.app import create_app


@pytest.fixture
def mock_config():
    return PythiaConfig()


@pytest.fixture
def app(mock_config):
    """Create app with fully mocked backends."""
    with (
        patch("pythia.server.app.OracleCache") as MockCache,
        patch("pythia.server.app.create_llm_client") as mock_create_llm_client,
        patch("pythia.server.app.SearxngClient") as MockSearxng,
    ):
        mock_cache = AsyncMock()
        mock_cache.health = AsyncMock(return_value=True)
        mock_cache.get_cache_size = AsyncMock(return_value=5)
        mock_cache.get_history = AsyncMock(
            return_value=[
                {
                    "query": "test",
                    "cache_hit": False,
                    "response_time_ms": 100,
                    "model_used": "qwen3.5:9b",
                    "created_at": "2025-01-01T00:00:00",
                }
            ]
        )
        mock_cache.get_stats = AsyncMock(
            return_value={
                "total_searches": 10,
                "cache_hits": 3,
                "cache_hit_rate": 0.3,
                "avg_response_ms": 200,
            }
        )
        mock_cache.clear_cache = AsyncMock(return_value=5)
        mock_cache.connect = AsyncMock()
        mock_cache.close = AsyncMock()
        MockCache.return_value = mock_cache

        mock_ollama = MagicMock()
        mock_ollama.health = AsyncMock(return_value=True)
        mock_ollama.close = AsyncMock()
        mock_ollama.warm_up = AsyncMock()
        mock_ollama.model = "qwen3.5:9b"
        mock_create_llm_client.return_value = mock_ollama

        mock_searxng = MagicMock()
        mock_searxng.health = AsyncMock(return_value=True)
        mock_searxng.close = AsyncMock()
        MockSearxng.return_value = mock_searxng

        application = create_app(mock_config)
        # Store mocks for test access
        application.state.mock_cache = mock_cache
        application.state.mock_ollama = mock_ollama
        application.state.mock_searxng = mock_searxng
        yield application


@pytest.fixture
def client(app):
    with TestClient(app, base_url="http://localhost") as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["oracle"] is True
    assert data["searxng"] is True
    assert data["llm"] is True
    assert data["cache_size"] == 5


def test_history_endpoint(client):
    resp = client.get("/history?limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["query"] == "test"


def test_history_validation(client):
    resp = client.get("/history?limit=0")
    assert resp.status_code == 422

    resp = client.get("/history?limit=1001")
    assert resp.status_code == 422


def test_stats_endpoint(client):
    resp = client.get("/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_searches"] == 10
    assert data["cache_hit_rate"] == 0.3


def test_clear_cache_endpoint(client):
    resp = client.delete("/cache")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 5


def test_embed_endpoint(client):
    resp = client.post("/embed", json={"text": "hello world"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["text"] == "hello world"
    assert data["dimensions"] == 384
    assert len(data["embedding"]) == 384


def test_embed_validation_empty(client):
    resp = client.post("/embed", json={"text": ""})
    assert resp.status_code == 422


def test_embed_validation_too_long(client):
    resp = client.post("/embed", json={"text": "x" * 10001})
    assert resp.status_code == 422


def test_search_validation_empty(client):
    resp = client.post("/search", json={"query": ""})
    assert resp.status_code == 422


def test_search_validation_too_long(client):
    resp = client.post("/search", json={"query": "x" * 4001})
    assert resp.status_code == 422


def test_research_validation_empty(client):
    resp = client.post("/research", json={"query": ""})
    assert resp.status_code == 422


def test_research_validation_max_rounds(client):
    resp = client.post("/research", json={"query": "test", "max_rounds": 0})
    assert resp.status_code == 422

    resp = client.post("/research", json={"query": "test", "max_rounds": 11})
    assert resp.status_code == 422


def test_continue_validation_empty_slug(client):
    resp = client.post("/research/continue/", json={})
    # FastAPI returns 404 for missing path segment or 405
    assert resp.status_code in (404, 405, 422)


def test_refine_validation_missing_directive(client):
    resp = client.post("/research/refine/test-slug", json={})
    assert resp.status_code == 422


def test_refine_validation_empty_directive(client):
    resp = client.post("/research/refine/test-slug", json={"directive": ""})
    assert resp.status_code == 422


def test_cors_headers(client):
    resp = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" in resp.headers


def test_web_page_can_load_nothing_from_elsewhere(client):
    page = client.get("/")
    assert page.headers["content-type"].startswith("text/html")
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy
    assert "http" not in policy and "unsafe" not in policy
    # What the page refers to exists, and a browser asks again after an upgrade
    for path in re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text):
        asset = client.get(path)
        assert asset.status_code == 200, path
        assert asset.headers["cache-control"] == "no-cache"


def test_unknown_host_names_are_refused(client):
    assert client.get("/health", headers={"host": "attacker.example"}).status_code == 400


def test_oracle_errors_are_a_503_with_a_reason(app, client):
    app.state.mock_cache.get_stats = AsyncMock(
        side_effect=oracledb.OperationalError("listener down")
    )
    response = client.get("/stats")
    assert response.status_code == 503
    assert response.json() == {"detail": "Oracle is not reachable right now."}


def test_a_continued_run_goes_by_its_question_not_its_slug(client, app):
    app.state.mock_cache.get_research_by_slug = AsyncMock(return_value={"query": "Is rice safe?"})
    started = []

    def start(self, label, events):
        started.append(label)
        raise HTTPException(418)

    with patch("pythia.server.app.RunRegistry.start", start):
        client.post("/research/continue/safe-rice", json={"background": True})
    assert started == ["Is rice safe?"]
