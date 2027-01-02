"""Tests for the Muse-Glimmer option — config, factory, client and CLI."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from pythia.cli import app
from pythia.config import PythiaConfig
from pythia.doctor import Problem, _check_llm
from pythia.server.llm_client import create_llm_client
from pythia.server.muse import MuseAnswerError, MuseClient


def _mock_http():
    mock_http = AsyncMock()
    mock_http.is_closed = False
    return mock_http


def test_muse_is_configured_but_not_the_default():
    cfg = PythiaConfig()
    assert cfg.backend == "ollama"
    assert cfg.model == cfg.ollama.model
    assert cfg.muse.base_url == "http://127.0.0.1:8020/v1"
    assert cfg.muse.model == "muse-glimmer"
    assert cfg.muse.timeout_read == 600
    assert cfg.muse.max_tokens == 4096
    assert cfg.muse.reasoning_effort == "low"


def test_muse_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("PYTHIA_MUSE_BASE_URL", "http://127.0.0.1:9000/v1")
    monkeypatch.setenv("PYTHIA_MUSE_MODEL", "other-model")
    monkeypatch.setenv("PYTHIA_MUSE_MAX_TOKENS", "8192")
    monkeypatch.setenv("PYTHIA_MUSE_REASONING_EFFORT", "medium")
    cfg = PythiaConfig()
    assert cfg.muse.base_url == "http://127.0.0.1:9000/v1"
    assert cfg.muse.model == "other-model"
    assert cfg.muse.max_tokens == 8192
    assert cfg.muse.reasoning_effort == "medium"


def test_factory_muse_backend_uses_muse_config():
    cfg = PythiaConfig()
    cfg.backend = "muse"
    cfg.muse.base_url = "http://127.0.0.1:8020/v1"
    cfg.muse.timeout_read = 300
    cfg.muse.max_tokens = 8192
    cfg.muse.reasoning_effort = "medium"
    client = create_llm_client(cfg)
    assert isinstance(client, MuseClient)
    assert client.model == "muse-glimmer"
    assert client.base_url == "http://127.0.0.1:8020/v1"
    assert client.timeout_read == 300
    assert client.max_tokens == 8192
    assert client.reasoning_effort == "medium"
    assert client.api_key == ""


def test_factory_muse_model_override():
    cfg = PythiaConfig()
    cfg.backend = "muse"
    client = create_llm_client(cfg, model_override="override-m")
    assert isinstance(client, MuseClient)
    assert client.model == "override-m"


def test_muse_backend_owns_the_active_model():
    cfg = PythiaConfig()
    cfg.backend = "muse"
    assert cfg.model == "muse-glimmer"
    cfg.use_model("another")
    assert cfg.muse.model == "another"
    assert cfg.ollama.model == "qwen3.5:9b"
    assert cfg.oci_genai.model == "xai.grok-4"


@pytest.mark.asyncio
async def test_muse_generate_sends_budget_and_effort_without_auth_or_sampling():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {"content": "The answer is 42.", "reasoning_content": "13 + 29 = 42."},
                "finish_reason": "stop",
            }
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.post = AsyncMock(return_value=mock_response)
        MockClient.return_value = mock_http

        result = await client.generate("system prompt", "What is 13+29?")
        assert result == "The answer is 42."

        call_args = mock_http.post.call_args
        payload = call_args.kwargs.get("json") or call_args[1].get("json")
        assert payload["model"] == "muse-glimmer"
        assert payload["stream"] is False
        assert payload["max_tokens"] == 4096
        assert payload["reasoning_effort"] == "low"
        assert not {"temperature", "top_p", "top_k"} & payload.keys()
        assert payload["messages"] == [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "What is 13+29?"},
        ]

        headers = call_args.kwargs.get("headers") or call_args[1].get("headers")
        assert "Authorization" not in headers


@pytest.mark.asyncio
async def test_muse_generate_json_mode_sets_response_format():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": '```json\n{"key": "value"}\n```'}}]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.post = AsyncMock(return_value=mock_response)
        MockClient.return_value = mock_http

        result = await client.generate("sys", "user", json_mode=True)
        payload = mock_http.post.call_args.kwargs.get("json")
        assert payload["response_format"] == {"type": "json_object"}
        assert result == '{"key": "value"}'


@pytest.mark.asyncio
async def test_muse_generate_errors_when_thinking_used_the_whole_budget():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer", max_tokens=64)
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {"content": None, "reasoning_content": "Thinking..."},
                "finish_reason": "length",
            }
        ]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.post = AsyncMock(return_value=mock_response)
        MockClient.return_value = mock_http

        with pytest.raises(MuseAnswerError, match="64 tokens thinking"):
            await client.generate("sys", "user")


@pytest.mark.asyncio
async def test_muse_generate_errors_on_any_empty_answer():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": None}, "finish_reason": "stop"}]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.post = AsyncMock(return_value=mock_response)
        MockClient.return_value = mock_http

        with pytest.raises(MuseAnswerError, match="no answer"):
            await client.generate("sys", "user")


@pytest.mark.asyncio
async def test_muse_stream_yields_content_and_not_thinking():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    sse_lines = [
        "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "13 + 29 = 42"}}]}),
        "",
        "data: " + json.dumps({"choices": [{"delta": {"content": "The answer "}}]}),
        "data: " + json.dumps({"choices": [{"delta": {"content": "is 42."}}]}),
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        "data: [DONE]",
    ]

    async def aiter_lines():
        for line in sse_lines:
            yield line

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.aiter_lines = aiter_lines

    class MockStream:
        async def __aenter__(self_inner):
            return mock_response

        async def __aexit__(self_inner, *a):
            return False

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.stream = MagicMock(return_value=MockStream())
        MockClient.return_value = mock_http

        chunks = [c async for c in client.generate_stream("sys", "user")]
        assert chunks == ["The answer ", "is 42."]
        payload = mock_http.stream.call_args.kwargs.get("json")
        assert payload["stream"] is True
        assert payload["max_tokens"] == 4096
        assert payload["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_muse_stream_errors_when_only_thinking_came_back():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer", max_tokens=32)
    sse_lines = [
        "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "Thinking..."}}]}),
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}),
        "data: [DONE]",
    ]

    async def aiter_lines():
        for line in sse_lines:
            yield line

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.aiter_lines = aiter_lines

    class MockStream:
        async def __aenter__(self_inner):
            return mock_response

        async def __aexit__(self_inner, *a):
            return False

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.stream = MagicMock(return_value=MockStream())
        MockClient.return_value = mock_http

        chunks = []
        with pytest.raises(MuseAnswerError, match="32 tokens thinking"):
            async for chunk in client.generate_stream("sys", "user"):
                chunks.append(chunk)
        assert chunks == []


@pytest.mark.asyncio
async def test_muse_health_uses_the_models_endpoint():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    mock_response = MagicMock()
    mock_response.status_code = 200

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.get = AsyncMock(return_value=mock_response)
        MockClient.return_value = mock_http

        assert await client.health() is True
        assert mock_http.get.call_args.args[0] == "http://127.0.0.1:8020/v1/models"


@pytest.mark.asyncio
async def test_muse_health_failure():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.get = AsyncMock(side_effect=httpx.ConnectError("refused"))
        MockClient.return_value = mock_http

        assert await client.health() is False


@pytest.mark.asyncio
async def test_muse_lists_its_configured_model():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    assert await client.list_models() == ["muse-glimmer"]


@pytest.mark.asyncio
async def test_muse_suggestions_use_json_mode():
    client = MuseClient(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": '["q1", "q2", "q3", "q4"]'}}]
    }
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as MockClient:
        mock_http = _mock_http()
        mock_http.post = AsyncMock(return_value=mock_response)
        MockClient.return_value = mock_http

        assert await client.generate_suggestions("query", "answer") == ["q1", "q2", "q3"]
        payload = mock_http.post.call_args.kwargs.get("json")
        assert payload["response_format"] == {"type": "json_object"}


def test_cli_accepts_the_muse_backend(monkeypatch, tmp_path):
    config_path = tmp_path / "pythia.yaml"
    config_path.write_text("muse:\n  model: muse-glimmer\n")
    captured = {}

    async def fake_query(cfg, query, **kwargs):
        captured["backend"] = cfg.backend
        captured["model"] = cfg.model

    monkeypatch.setattr("pythia.cli_runner.run_query", fake_query)
    runner = CliRunner()

    result = runner.invoke(
        app, ["query", "What is 13+29?", "--config", str(config_path), "--backend", "muse"]
    )

    assert result.exit_code == 0
    assert captured == {"backend": "muse", "model": "muse-glimmer"}


@pytest.mark.asyncio
async def test_doctor_names_the_muse_server_when_it_does_not_answer(monkeypatch):
    cfg = PythiaConfig()
    cfg.backend = "muse"

    class Unreachable:
        async def health(self):
            return False

        async def close(self):
            pass

    monkeypatch.setattr("pythia.server.llm_client.create_llm_client", lambda *a, **k: Unreachable())
    with pytest.raises(Problem) as caught:
        await _check_llm(cfg)
    assert "Muse-Glimmer" in str(caught.value)
    assert "PYTHIA_MUSE_BASE_URL" in caught.value.fix


@pytest.mark.asyncio
async def test_doctor_does_not_ask_for_an_ollama_pull_for_muse(monkeypatch):
    cfg = PythiaConfig()
    cfg.backend = "muse"

    class Reachable:
        async def health(self):
            return True

        async def list_models(self):
            return ["muse-glimmer"]

        async def generate(self, system, user, json_mode=False, model=None):
            return "Ready."

        async def close(self):
            pass

    monkeypatch.setattr("pythia.server.llm_client.create_llm_client", lambda *a, **k: Reachable())
    detail = await _check_llm(cfg)
    assert "muse-glimmer answered" in detail
