"""OCI GenAI client — OpenAI-compatible HTTP backend for Pythia."""

from __future__ import annotations

from pythia.server.openai_compat import OpenAICompatClient


class OciGenAIClient(OpenAICompatClient):
    """Async client for an OpenAI-compatible OCI GenAI proxy."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "oci-genai",
        timeout_read: int = 180,
    ):
        super().__init__(base_url=base_url, model=model, api_key=api_key, timeout_read=timeout_read)
