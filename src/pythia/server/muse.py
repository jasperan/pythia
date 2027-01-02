"""Muse-Glimmer client — a local model behind an OpenAI-compatible server (ExLlamaV3/TabbyAPI)."""

from __future__ import annotations

from pythia.server.openai_compat import OpenAICompatClient


class MuseAnswerError(ValueError):
    """Muse-Glimmer answered with no content, for example after spending its tokens thinking."""


class MuseClient(OpenAICompatClient):
    """Async client for a local Muse-Glimmer server."""

    # TabbyAPI serves /v1/models; /v1/health does not exist.
    health_path = "/models"

    def __init__(
        self,
        base_url: str,
        model: str = "muse-glimmer",
        timeout_read: int = 600,
        max_tokens: int = 4096,
        reasoning_effort: str = "low",
    ):
        super().__init__(base_url=base_url, model=model, timeout_read=timeout_read)
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def _payload(
        self,
        system: str,
        user: str,
        model: str | None,
        *,
        stream: bool,
        json_mode: bool = False,
    ) -> dict:
        payload = super()._payload(system, user, model, stream=stream, json_mode=json_mode)
        # Thinking counts against max_tokens, and below about 1,024 the model may send no answer.
        # The server applies its own sampling defaults when none are sent.
        payload["max_tokens"] = self.max_tokens
        payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _no_answer(self, finish_reason: str | None) -> MuseAnswerError:
        if finish_reason == "length":
            return MuseAnswerError(
                f"Muse-Glimmer spent all {self.max_tokens} tokens thinking and sent no answer. "
                "Raise muse.max_tokens, or use a lower muse.reasoning_effort."
            )
        return MuseAnswerError(
            f"Muse-Glimmer sent no answer (finish_reason={finish_reason or 'missing'})."
        )

    def _answer(self, data: dict) -> str:
        choices = data.get("choices") or []
        if not choices:
            raise self._no_answer(None)
        choice = choices[0]
        content = (choice.get("message") or {}).get("content")
        if not content:
            raise self._no_answer(choice.get("finish_reason"))
        return content

    def _after_stream(self, finish_reason: str | None, saw_content: bool) -> None:
        if not saw_content:
            raise self._no_answer(finish_reason)
