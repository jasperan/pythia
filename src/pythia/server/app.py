"""FastAPI server: search and research as event streams, plus the web interface."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import httpx
import oracledb
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pythia import __version__, embeddings
from pythia.config import PythiaConfig
from pythia.paths import WEB_ROOT, skills_dir
from pythia.server.grounding import verify_grounding
from pythia.server.llm_client import LLMClient, create_llm_client
from pythia.server.memory_map import layout
from pythia.server.oracle_cache import OracleCache
from pythia.server.research import ResearchAgent, ResearchFailed, public_source
from pythia.server.runs import RunRegistry
from pythia.server.searxng import SearxngClient
from pythia.server.search import SearchOrchestrator
from pythia.skills import SkillLoader

logger = logging.getLogger(__name__)

# The page renders text written by an LLM about text written by strangers. The interface never turns
# either into HTML, and this policy makes sure that a mistake there still could not load anything.
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class _Assets(StaticFiles):
    """Web assets that browsers check on every load, so an upgrade never mixes old and new modules."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=20000)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    model: str | None = None
    deep: bool = False
    rewrite: bool = False
    fresh: bool = Field(False, description="Skip memory and replace what it holds for the question")
    reuse: str | None = Field(
        None,
        pattern=r"^[0-9a-fA-F]{32}$",
        description="Id of a stored answer to show, as given by a near_miss event",
    )
    conversation_history: list[ConversationMessage] | None = Field(None, max_length=20)


class ResearchOptions(BaseModel):
    model: str | None = None
    max_rounds: int | None = Field(None, ge=1, le=10)
    background: bool = Field(
        False, description="Keep going when the client disconnects. Reattach with the X-Run-Id"
    )


class ResearchRequest(ResearchOptions):
    query: str = Field(..., min_length=1, max_length=4000)
    skill: str | None = None


class ContinueRequest(ResearchOptions):
    focus: str | None = Field(None, max_length=4000)


class RefineRequest(ResearchOptions):
    directive: str = Field(..., min_length=1, max_length=4000)


class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)


async def _as_sse(events: AsyncIterator) -> AsyncIterator[dict]:
    """Encode events for the wire. A failure ends the stream with a ``done`` that says why."""
    try:
        async for event in events:
            yield {"event": event.event_type.value, "data": json.dumps(event.data)}
    except ResearchFailed as exc:
        yield {"event": "done", "data": json.dumps({"error": str(exc)})}
    except Exception as exc:
        logger.exception("Stream failed")
        error = str(exc) or type(exc).__name__
        yield {"event": "done", "data": json.dumps({"error": error})}


async def _warm_up(llm: LLMClient) -> None:
    """Load every model, so that the first question does not pay for it."""
    loading = {
        "language model": llm.warm_up(),
        "embedding model": asyncio.to_thread(embeddings.warm_up),
    }
    for name, outcome in zip(
        loading, await asyncio.gather(*loading.values(), return_exceptions=True), strict=True
    ):
        if isinstance(outcome, Exception):
            logger.warning("Could not preload the %s: %s", name, outcome)


def create_app(config: PythiaConfig) -> FastAPI:
    llm = create_llm_client(config)
    cache = OracleCache(
        dsn=config.oracle.dsn,
        user=config.oracle.user,
        password=config.oracle.password,
        similarity_threshold=config.oracle.cache_similarity_threshold,
        verify=config.oracle.cache_verify,
        judge=llm,
    )
    searxng = SearxngClient(
        base_url=config.searxng.base_url,
        max_results=config.searxng.max_results,
        categories=config.searxng.categories,
        similarity=embeddings.similarities,
    )
    runs = RunRegistry()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await cache.connect()
        warming = asyncio.create_task(_warm_up(llm))
        yield
        warming.cancel()
        await runs.close()
        await llm.close()
        await searxng.close()
        await cache.close()

    app = FastAPI(title="Pythia", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Run-Id"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=config.server.allowed_hosts)

    orchestrator = SearchOrchestrator(
        ollama=llm,
        cache=cache,
        searxng=searxng,
        cache_max_age_hours=config.oracle.cache_max_age_hours,
        cache_max_age_hours_timely=config.oracle.cache_max_age_hours_timely,
    )

    @app.exception_handler(oracledb.Error)
    async def database_unavailable(_: Request, exc: oracledb.Error):
        logger.warning("Database request failed: %s", exc)
        return JSONResponse({"detail": "Oracle is not reachable right now."}, status_code=503)

    def make_agent(max_rounds: int | None) -> ResearchAgent:
        research_config = config.research
        if max_rounds is not None:
            research_config = research_config.model_copy(update={"max_rounds": max_rounds})
        return ResearchAgent(
            ollama=llm,
            cache=cache,
            searxng=searxng,
            config=research_config,
            skills_dir=skills_dir(),
        )

    def respond(label: str, events: AsyncIterator, options: ResearchOptions) -> EventSourceResponse:
        if not options.background:
            return EventSourceResponse(_as_sse(events))
        run = runs.start(label, _as_sse(events))
        return EventSourceResponse(run.follow(), headers={"X-Run-Id": run.id})

    # --- Asking ---------------------------------------------------------------------------------

    @app.post("/search")
    async def search(req: SearchRequest):
        """Answer one question. Streams status, cache, source, token, grounding and done events."""
        history = [m.model_dump() for m in req.conversation_history or []]
        return EventSourceResponse(
            _as_sse(
                orchestrator.search(
                    req.query,
                    model_override=req.model,
                    deep=req.deep,
                    rewrite=req.rewrite,
                    conversation_history=history or None,
                    fresh=req.fresh,
                    reuse=req.reuse,
                )
            )
        )

    @app.post("/research")
    async def research(req: ResearchRequest):
        """Research a question over several rounds and stream a cited report."""
        agent = make_agent(req.max_rounds)
        events = agent.research(req.query, model_override=req.model, skill_override=req.skill)
        return respond(req.query, events, req)

    @app.post("/research/continue/{slug}")
    async def continue_research(slug: str, req: ContinueRequest):
        """Look for what a stored session missed."""
        label = req.focus
        if not label:
            stored = await cache.get_research_by_slug(slug)
            label = stored["query"] if stored else slug
        agent = make_agent(req.max_rounds)
        events = agent.continue_research(slug, focus=req.focus, model_override=req.model)
        return respond(label, events, req)

    @app.post("/research/refine/{slug}")
    async def refine_research(slug: str, req: RefineRequest):
        """Dig into one aspect of a stored session."""
        agent = make_agent(req.max_rounds)
        events = agent.refine_research(slug, directive=req.directive, model_override=req.model)
        return respond(req.directive, events, req)

    # --- Background runs ------------------------------------------------------------------------

    def find_run(run_id: str):
        if run := runs.get(run_id):
            return run
        raise HTTPException(404, f"No research run '{run_id}'.")

    @app.get("/runs")
    async def list_runs():
        """Research still in progress."""
        return [run.describe() for run in runs.active()]

    @app.get("/runs/{run_id}")
    async def follow_run(run_id: str):
        """Replay a background run from its first event, then follow it live."""
        return EventSourceResponse(find_run(run_id).follow())

    @app.delete("/runs/{run_id}")
    async def cancel_run(run_id: str):
        await runs.cancel(find_run(run_id))
        return {"cancelled": run_id}

    # --- What Pythia remembers ------------------------------------------------------------------

    @app.get("/research")
    async def list_research(limit: int = Query(50, ge=1, le=200)):
        """Stored research, latest version of each, newest first."""
        return await cache.list_research(limit)

    @app.get("/research/{slug}")
    async def get_research(slug: str):
        """A stored report with its findings, its sources and how well they support it."""
        stored = await cache.get_research_by_slug(slug)
        if not stored:
            raise HTTPException(404, f"No research called '{slug}'.")
        findings = await cache.get_findings_for_research(stored["id"])
        sources = [source for finding in findings for source in finding["sources"]]
        evidence = {s["index"]: s["evidence"] for s in sources if "evidence" in s}
        grounding = verify_grounding(stored["report"] or "", sources, evidence)
        for finding in findings:
            finding["sources"] = [public_source(s) for s in finding["sources"]]
        return {
            **stored,
            "findings": findings,
            "sources": [public_source(s) for s in sources],
            "grounding": grounding.to_event(),
        }

    @app.delete("/research/{slug}")
    async def delete_research(slug: str):
        """Forget a session, its findings and every version of its report."""
        deleted = await cache.delete_research(slug)
        if not deleted:
            raise HTTPException(404, f"No research called '{slug}'.")
        return {"deleted": deleted}

    @app.get("/memory/map")
    async def memory_map(limit: int = Query(400, ge=1, le=1000)):
        """Remembered answers and findings on a plane, related ones close together."""
        return await asyncio.to_thread(layout, await cache.memory_vectors(limit))

    @app.get("/history")
    async def history(limit: int = Query(20, ge=1, le=1000)):
        return await cache.get_history(limit)

    @app.get("/stats")
    async def stats():
        return await cache.get_stats()

    @app.delete("/cache")
    async def clear_cache():
        return {"deleted": await cache.clear_cache()}

    # --- Service --------------------------------------------------------------------------------

    @app.get("/health")
    async def health():
        oracle_ok, searxng_ok, llm_ok = await asyncio.gather(
            cache.health(), searxng.health(), llm.health()
        )
        return {
            "oracle": oracle_ok,
            "searxng": searxng_ok,
            "llm": llm_ok,
            # As of the latest search
            "engines_refusing": searxng.unresponsive,
            "cache_size": await cache.get_cache_size() if oracle_ok else 0,
            "backend": config.backend,
            "model": config.model,
            "version": __version__,
        }

    @app.get("/models")
    async def models():
        """Models the backend can serve, the configured one first."""
        try:
            available = await llm.list_models()
        except httpx.HTTPError as exc:
            raise HTTPException(503, "The LLM backend is not reachable right now.") from exc
        return {
            "default": config.model,
            "models": sorted(available, key=lambda m: m != config.model),
        }

    @app.get("/skills")
    async def list_skills():
        return [
            {"name": s.name, "description": s.description, "triggers": s.triggers}
            for s in SkillLoader(skills_dir()).list_skills()
        ]

    @app.post("/embed")
    def embed_text(req: EmbedRequest):
        return {
            "text": req.text,
            "embedding": embeddings.generate_embedding_list(req.text),
            "dimensions": embeddings.DIMENSIONS,
            "model": embeddings.MODEL_NAME,
        }

    # --- Web interface --------------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(
            WEB_ROOT / "index.html",
            headers={
                "Content-Security-Policy": _CSP,
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-cache",
            },
        )

    app.mount("/static", _Assets(directory=WEB_ROOT / "static"), name="static")

    return app
