"""OpenAI-compatible chat client shared by the OCI proxy and Muse-Glimmer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from pythia.server.ollama import _strip_json_fences, generate_suggestions


class OpenAICompatClient:
    """Async client for an OpenAI-compatible ``/chat/completions`` endpoint."""

    health_path = "/health"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_read: int = 180,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_read = timeout_read
        self._client: httpx.AsyncClient | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=10.0, read=float(self.timeout_read), write=10.0, pool=10.0
                ),
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def _payload(
        self,
        system: str,
        user: str,
        model: str | None,
        *,
        stream: bool,
        json_mode: bool = False,
    ) -> dict:
        payload = {
            "model": model or self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _answer(self, data: dict) -> str:
        """The reply text in a non-streaming response."""
        choices = data.get("choices") or []
        if not choices:
            return ""
        return (choices[0].get("message") or {}).get("content", "") or ""

    def _after_stream(self, finish_reason: str | None, saw_content: bool) -> None:
        """Called once the stream ends, before the caller sees the last token."""

    async def generate_stream(
        self, system: str, user: str, model: str | None = None
    ) -> AsyncIterator[str]:
        """Stream tokens from an OpenAI-compatible chat completion endpoint."""
        payload = self._payload(system, user, model, stream=True)
        client = self._get_client()
        finish_reason = None
        saw_content = False
        async with client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self._headers(),
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if not line.startswith("data: "):
                    continue
                data = line[len("data: ") :].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                content = delta.get("content", "")
                if content:
                    saw_content = True
                    yield content
        self._after_stream(finish_reason, saw_content)

    async def generate(
        self,
        system: str,
        user: str,
        json_mode: bool = False,
        model: str | None = None,
    ) -> str:
        """Non-streaming generation. Returns complete response text."""
        payload = self._payload(system, user, model, stream=False, json_mode=json_mode)
        client = self._get_client()
        resp = await client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self._headers(),
        )
        resp.raise_for_status()
        content = self._answer(resp.json())
        if json_mode and content:
            content = _strip_json_fences(content)
        return content

    async def generate_suggestions(
        self, query: str, answer: str, model: str | None = None
    ) -> list[str]:
        """Generate follow-up question suggestions based on query and answer."""
        return await generate_suggestions(self.generate, query, answer, model=model)

    async def warm_up(self) -> None:
        """Nothing to do: the server keeps its model loaded."""

    async def list_models(self) -> list[str]:
        """The endpoint serves whatever model it is asked for, so offer the configured one."""
        return [self.model]

    async def health(self) -> bool:
        """Check if the server is reachable."""
        try:
            client = self._get_client()
            resp = await client.get(f"{self.base_url}{self.health_path}", headers=self._headers())
            return resp.status_code == 200
        except httpx.HTTPError:
            return False
