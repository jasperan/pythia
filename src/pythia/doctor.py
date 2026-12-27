"""``pythia doctor``: check every dependency and say how to fix what is wrong."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from urllib.parse import urlparse

import httpx
import oracledb
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from pythia.config import PythiaConfig


class Problem(Exception):
    """A failed check, with the command or setting that fixes it."""

    def __init__(self, message: str, fix: str):
        super().__init__(message)
        self.fix = fix


async def _check_llm(cfg: PythiaConfig) -> str:
    from pythia.server.llm_client import create_llm_client

    llm = create_llm_client(cfg)
    try:
        if not await llm.health():
            if cfg.backend == "ollama":
                raise Problem(
                    f"nothing answers at {cfg.ollama.base_url}",
                    "Start it with `ollama serve`, or set PYTHIA_OLLAMA_BASE_URL.",
                )
            raise Problem(
                f"the OCI proxy does not answer at {cfg.oci_genai.base_url}",
                "Start it with `python oci-genai/proxy.py`. See oci-genai/README.md.",
            )
        models = await llm.list_models()
        if cfg.model not in models and f"{cfg.model}:latest" not in models:
            raise Problem(f"model {cfg.model} is not pulled", f"ollama pull {cfg.model}")
        started = time.monotonic()
        await llm.generate("Reply with one word.", "Say ready.")
        return f"{cfg.model} answered in {time.monotonic() - started:.1f} s"
    finally:
        await llm.close()


async def _check_searxng(cfg: PythiaConfig) -> str:
    from pythia.server.searxng import SearxngClient

    client = SearxngClient(cfg.searxng.base_url, categories=cfg.searxng.categories)
    try:
        results = await client.search("oracle of delphi")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 403:
            raise Problem(
                "SearXNG refuses JSON requests",
                "Add `json` under `search: formats:` in its settings.yml.",
            ) from exc
        raise
    except httpx.TransportError as exc:
        raise Problem(
            f"nothing answers at {cfg.searxng.base_url}",
            "docker compose up -d searxng, or set PYTHIA_SEARXNG_BASE_URL.",
        ) from exc
    finally:
        await client.close()
    silent = f". Not responding: {', '.join(client.unresponsive)}" if client.unresponsive else ""
    if not results:
        raise Problem(
            f"a test search returned nothing{silent}",
            "Search engines may be rate limiting this address. Wait, or enable others in "
            "searxng/settings.yml.",
        )
    return f"{len(results)} results for a test search{silent}"


async def _check_oracle(cfg: PythiaConfig) -> str:
    from pythia.server.oracle_cache import OracleCache

    cache = OracleCache(cfg.oracle.dsn, cfg.oracle.user, cfg.oracle.password)
    await cache.connect()
    try:
        answers = await cache.get_cache_size()
        sessions = len(await cache.list_research(200))
        return f"schema ready, {answers} answers and {sessions} research sessions remembered"
    except oracledb.Error as exc:
        code = getattr(exc.args[0], "full_code", "") if exc.args else ""
        if code == "ORA-01017":
            raise Problem(
                f"the password for {cfg.oracle.user} was rejected",
                "Set PYTHIA_ORACLE_PASSWORD to the value the database was started with.",
            ) from exc
        if code == "ORA-01031":
            raise Problem(
                f"{cfg.oracle.user} may not create tables",
                f"As an administrator: GRANT DB_DEVELOPER_ROLE TO {cfg.oracle.user}",
            ) from exc
        raise Problem(
            f"no connection to {cfg.oracle.dsn} ({code or exc})",
            "docker compose up -d oracle (the first start takes a minute), or set "
            "PYTHIA_ORACLE_DSN.",
        ) from exc
    finally:
        await cache.close()


async def _check_models(_: PythiaConfig) -> str:
    from pythia.embeddings import DIMENSIONS, MODEL_NAME, generate_embedding_list
    from pythia.server import question_match

    started = time.monotonic()
    generate_embedding_list("ready")
    if question_match._get_verifier() is None:
        raise Problem(
            f"{question_match.VERIFIER_MODEL} could not be loaded",
            "It is downloaded once from Hugging Face; check the connection. Until then only "
            "near-identical questions are answered from memory.",
        )
    return f"{MODEL_NAME} ({DIMENSIONS} dimensions) and verifier loaded in " + (
        f"{time.monotonic() - started:.1f} s"
    )


_CHECKS: list[tuple[str, Callable[[PythiaConfig], Awaitable[str]], bool]] = [
    # name, check, whether Pythia can answer at all without it
    ("Language model", _check_llm, True),
    ("Web search", _check_searxng, True),
    ("Memory", _check_oracle, False),
    ("Local models", _check_models, False),
]


async def run_checks(cfg: PythiaConfig, config_path: str) -> bool:
    """Run every check and print the outcome. Returns False when a required one failed."""
    console = Console(highlight=False)
    host = urlparse(f"//{cfg.server.host}:{cfg.server.port}")
    console.print(f"\n[bold]Pythia[/] · {config_path} · serves on {host.netloc}\n")
    healthy = True
    for name, check, required in _CHECKS:
        fix = ""
        with console.status(f"{name}..."):
            try:
                detail, mark = await check(cfg), "[green]ok[/]"
            except Problem as problem:
                detail, fix = str(problem), problem.fix
                mark = "[red]fail[/]" if required else "[yellow]warn[/]"
                healthy = healthy and not required
            except Exception as exc:
                detail, mark = f"{type(exc).__name__}: {exc}", "[red]fail[/]"
                healthy = healthy and not required
        row = Table.grid(padding=(0, 2))
        row.add_column(width=6)
        row.add_column(width=14)
        row.add_column()
        row.add_row(f"  {mark}", name, escape(detail))
        if fix:
            row.add_row("", "", f"[dim]{escape(fix)}[/]")
        console.print(row)
    console.print()
    if healthy:
        console.print("Ready. Run [bold]pythia serve[/] and open the address it prints.\n")
    return healthy
