"""Config loader and config-path resolution helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar, Literal, get_origin

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_NAME = "pythia.yaml"


class _Section(BaseModel):
    """A config section whose every field can be set as ``PYTHIA_<SECTION>_<FIELD>``.

    The environment wins over ``pythia.yaml``, so a container or a shell can point at different
    services, or supply a password, without editing a tracked file. Lists are comma-separated.
    """

    env_section: ClassVar[str] = ""

    @model_validator(mode="before")
    @classmethod
    def env_overrides(cls, data):
        data = dict(data) if isinstance(data, dict) else {}
        for name, info in cls.model_fields.items():
            value = os.environ.get(f"PYTHIA_{cls.env_section}_{name.upper()}")
            if value:
                is_list = get_origin(info.annotation) is list
                data[name] = [v.strip() for v in value.split(",")] if is_list else value
        return data


class ServerConfig(_Section):
    env_section: ClassVar[str] = "SERVER"

    # Loopback by default: the API has no authentication, so binding every interface would expose
    # search/research endpoints (and cache deletion) to the local network.
    host: str = "127.0.0.1"
    port: int = 8900
    # Explicit localhost origins rather than a wildcard, which would let any website the user visits
    # read this API's responses.
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    # Host headers the server answers to. Without this check a website could rebind its own DNS name
    # to 127.0.0.1 and talk to Pythia as a same-origin page. Add your hostname to serve a LAN.
    allowed_hosts: list[str] = Field(default_factory=lambda: ["localhost", "127.0.0.1"])


class OllamaConfig(_Section):
    env_section: ClassVar[str] = "OLLAMA"

    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    # Ollama loads models with a 4k window unless told otherwise and silently drops whatever does
    # not fit. A research synthesis prompt alone runs to roughly 10k tokens.
    num_ctx: int = 16384


class OciGenAIConfig(_Section):
    env_section: ClassVar[str] = "OCI_GENAI"

    base_url: str = "http://localhost:9999/v1"
    model: str = "xai.grok-4"
    api_key: str = "oci-genai"
    timeout_read: int = 180

    @model_validator(mode="before")
    @classmethod
    def shared_proxy_key(cls, data):
        """The proxy reads OCI_PROXY_API_KEY, so accept the same variable on this side."""
        data = dict(data) if isinstance(data, dict) else {}
        if key := os.environ.get("OCI_PROXY_API_KEY"):
            data["api_key"] = key
        return data


class MuseConfig(_Section):
    """Muse-Glimmer, a local reasoning model behind an OpenAI-compatible server."""

    env_section: ClassVar[str] = "MUSE"

    base_url: str = "http://127.0.0.1:8020/v1"
    model: str = "muse-glimmer"
    # A hard question took over two minutes; the server answers after thinking for a while.
    timeout_read: int = 600
    # Thinking counts against this. Below about 1,024 the model can send no answer at all.
    max_tokens: int = 4096
    # low suits chat; medium or more for harder work. The server's own default is xhigh.
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "low"


class SearxngConfig(_Section):
    env_section: ClassVar[str] = "SEARXNG"

    base_url: str = "http://localhost:8889"
    max_results: int = 8
    categories: list[str] = Field(default_factory=lambda: ["general"])


class OracleConfig(_Section):
    env_section: ClassVar[str] = "ORACLE"

    dsn: str = "localhost:1523/FREEPDB1"
    user: str = "pythia"
    password: str = ""
    # Cosine similarity a stored question needs before it is even considered. This only shortlists:
    # with cache_verify on, a second model decides whether the two questions share an answer.
    cache_similarity_threshold: float = 0.75
    cache_verify: bool = True
    # 0 = unlimited; >0 bypasses stale cache for time-sensitive queries
    # How old a stored answer may be to be reused, 0 for any age. The second limit is for questions
    # that ask about now: prices, releases, this year.
    cache_max_age_hours: float = 720.0
    cache_max_age_hours_timely: float = 24.0


class ResearchConfig(_Section):
    env_section: ClassVar[str] = "RESEARCH"

    max_rounds: int = 3
    max_sub_queries: int = 5
    deep_scrape: bool = True
    recall_threshold: float = 0.70
    max_completeness_checks: int = 2
    # Cross-session contradiction/update detection against recalled findings
    evolution_check: bool = True


class TuiConfig(_Section):
    env_section: ClassVar[str] = "TUI"

    theme: str = "dark"


class PythiaConfig(BaseModel):
    backend: Literal["ollama", "oci-genai", "muse"] = "ollama"
    server: ServerConfig = Field(default_factory=ServerConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    oci_genai: OciGenAIConfig = Field(default_factory=OciGenAIConfig)
    muse: MuseConfig = Field(default_factory=MuseConfig)
    searxng: SearxngConfig = Field(default_factory=SearxngConfig)
    oracle: OracleConfig = Field(default_factory=OracleConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    tui: TuiConfig = Field(default_factory=TuiConfig)

    @property
    def _active_backend(self) -> OllamaConfig | OciGenAIConfig | MuseConfig:
        if self.backend == "ollama":
            return self.ollama
        if self.backend == "oci-genai":
            return self.oci_genai
        return self.muse

    @property
    def model(self) -> str:
        """The model of whichever backend is active."""
        return self._active_backend.model

    def use_model(self, name: str) -> None:
        """Switch the active backend to another model."""
        self._active_backend.model = name


def load_config(path: str | Path) -> PythiaConfig:
    """Load config from YAML file. Missing sections get defaults."""
    resolved = resolve_config_path(path)
    if resolved is None:
        return PythiaConfig()
    with resolved.open() as f:
        data = yaml.safe_load(f) or {}
    return PythiaConfig(**data)


def resolve_config_path(path: str | Path = DEFAULT_CONFIG_NAME) -> Path | None:
    """Resolve the config path using CLI/env precedence.

    Resolution order:
    1. Explicit ``--config`` path when it is not the default filename.
    2. ``PYTHIA_CONFIG`` when the caller is using the default filename.
    3. ``pythia.yaml`` in the current working directory.
    """
    requested = Path(path).expanduser()

    if requested != Path(DEFAULT_CONFIG_NAME):
        return requested.resolve() if requested.exists() else None

    env_path = os.environ.get("PYTHIA_CONFIG")
    if env_path:
        env_candidate = Path(env_path).expanduser()
        return env_candidate.resolve() if env_candidate.exists() else None

    return requested.resolve() if requested.exists() else None
