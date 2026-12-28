"""Search orchestrator — ties SearXNG, the LLM and Oracle's memory together."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum

from pythia.server.grounding import cited_indices, verify_grounding
from pythia.server.llm_client import LLMClient
from pythia.server.ollama import build_search_prompt
from pythia.server.oracle_cache import CacheEntry, CacheLookup, NearMiss, OracleCache
from pythia.server.searxng import SearchResult, SearxngClient
from pythia.scraper import scrape_urls, select_passages

logger = logging.getLogger(__name__)

_CHARS_PER_PAGE = 4500
_PAGES_READ = 5
# One slow site should not hold up the answer.
_READING_SECONDS = 5.0

# Signals that a query is time-sensitive: the user wants current information, so
# a stale cached answer is worse than paying the cost of a fresh web search.
_TIME_SENSITIVE_RE = re.compile(
    r"\b(?:"
    r"latest|breaking|news|today|current(?:ly)?|now|recent(?:ly)?|updated?|"
    r"prices?|stocks?|forecast|election|results?|score|live|released?|"
    r"launch(?:es|ed)?|announc(?:es|ed)?|versions?|status|"
    r"as of|release notes|this week|this month|this year"
    r")\b|\b(?:19|20)\d{2}\b",
    re.IGNORECASE,
)

# Search engines match words. Given a whole paragraph they match the story around the question.
_LONGEST_SEARCH = 200

# An opening like this is not worth remembering. Next time may turn up more.
_FOUND_NOTHING_RE = re.compile(
    r"\bfound nothing\b"
    r"|\bno (?:specific |relevant |direct )?(?:information|data|details)\b"
    r"|\b(?:do|does|did) not (?:contain|provide|mention|include|address|specify)\b",
    re.IGNORECASE,
)

_REWRITE_SYSTEM = (
    "Rewrite the user's question into a concise, search-engine-optimized query. "
    "Return ONLY the rewritten query, nothing else. No quotes, no explanation."
)
_STANDALONE_SYSTEM = (
    "You turn a follow-up into a question for a stranger who has not seen the conversation. "
    "Replace pronouns and references with what they stand for, and describe names that could mean "
    'several things: "the Pythia, priestess at Delphi", not "the Pythia". Keep it to one short '
    "question. If the follow-up already stands on its own, return it unchanged. Return ONLY the "
    "question, nothing else. No quotes."
)


def is_time_sensitive(query: str) -> bool:
    """Heuristic: does this query want current/fresh information?

    Matches explicit time markers (a 4-digit year, words like ``latest``) and
    implicit ones (``price``, ``stock``, ``release``) at word boundaries. Used
    to decide whether a stale cache entry should be bypassed in favor of a live
    web search.
    """
    return _TIME_SENSITIVE_RE.search(query) is not None


class EventType(StrEnum):
    STATUS = "status"
    CACHE = "cache"
    SOURCE = "source"
    TOKEN = "token"
    DONE = "done"
    SUGGESTIONS = "suggestions"
    GROUNDING = "grounding"


@dataclass
class SearchEvent:
    event_type: EventType
    data: dict


class SearchOrchestrator:
    def __init__(
        self,
        ollama: LLMClient,
        cache: OracleCache,
        searxng: SearxngClient,
        cache_max_age_hours: float = 0.0,
        cache_max_age_hours_timely: float = 0.0,
    ):
        self.ollama = ollama
        self.cache = cache
        self.searxng = searxng
        self.cache_max_age_hours = cache_max_age_hours
        self.cache_max_age_hours_timely = cache_max_age_hours_timely

    def _objection(self, cached: CacheEntry, query: str, wanted_model: str | None) -> str:
        """Why an answer to the same question should still not be reused, or an empty string."""
        if wanted_model and wanted_model != cached.model_used:
            return f"{cached.model_used} answered it, not {wanted_model}"
        limit = self.cache_max_age_hours
        if is_time_sensitive(query) and self.cache_max_age_hours_timely > 0:
            limit = min(limit or float("inf"), self.cache_max_age_hours_timely)
        if limit <= 0 or cached.created_at is None:
            return ""
        created = cached.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        hours = (datetime.now(timezone.utc) - created).total_seconds() / 3600
        if hours <= limit:
            return ""
        return (
            f"the answer is {hours / 24:.0f} days old"
            if hours >= 48
            else (f"the answer is {hours:.0f} hours old")
        )

    async def _reword(self, system: str, prompt: str, query: str, model: str | None) -> str:
        try:
            result = await self.ollama.generate(system, prompt, model=model)
        except Exception as exc:
            logger.warning("Rewording %r failed, searching for it as typed: %s", query, exc)
            return query
        reworded = result.strip().strip("\"'")
        return reworded if len(reworded) > 2 else query

    async def rewrite_query(self, query: str, model: str | None = None) -> str:
        """Use LLM to rewrite a conversational query into a search-optimized one."""
        return await self._reword(_REWRITE_SYSTEM, query, query, model)

    async def standalone_question(
        self, query: str, history: list[dict], model: str | None = None
    ) -> str:
        """Resolve a follow-up such as "and in winter?" against the conversation so far."""
        turns = "\n".join(f"{m['role'].upper()}: {m['content'][:500]}" for m in history[-6:])
        prompt = f"Conversation:\n{turns}\n\nFollow-up: {query}"
        return await self._reword(_STANDALONE_SYSTEM, prompt, query, model)

    async def _search_web(self, query: str, model: str) -> tuple[str, list[SearchResult]]:
        """The results, and what was searched for: the question, or its gist when it is long."""
        terms = query
        if len(query) > _LONGEST_SEARCH:
            terms = (await self.rewrite_query(query, model=model))[:_LONGEST_SEARCH]
        return terms, await self.searxng.search(terms)

    async def _lookup(self, query: str) -> CacheLookup:
        try:
            return await self.cache.lookup(query)
        except Exception as exc:
            logger.warning("Memory lookup failed, answering from the web: %s", exc)
            return CacheLookup(None, "")

    async def _stored(self, entry_id: str) -> CacheEntry | None:
        try:
            return await self.cache.get_entry(entry_id)
        except Exception as exc:
            logger.warning("Could not load stored answer %s: %s", entry_id, exc)
            return None

    async def _remember(self, **entry) -> str:
        """Store an answer. Losing it is not worth failing a question that was answered."""
        try:
            return await self.cache.store(**entry)
        except Exception as exc:
            logger.warning("Could not store the answer: %s", exc)
            return ""

    async def _record(self, query: str, *, cache_hit: bool, elapsed_ms: int, model: str) -> None:
        try:
            await self.cache.record_search(
                query, cache_hit=cache_hit, response_time_ms=elapsed_ms, model_used=model
            )
        except Exception as exc:
            logger.warning("Could not record the search in history: %s", exc)

    async def _suggest(self, query: str, answer: str, entry_id: str, model: str) -> list[str]:
        suggestions = await self.ollama.generate_suggestions(query, answer, model=model)
        if suggestions and entry_id:
            try:
                await self.cache.attach_suggestions(entry_id, suggestions)
            except Exception as exc:
                logger.warning("Could not store follow-up questions: %s", exc)
        return suggestions

    async def search(
        self,
        query: str,
        model_override: str | None = None,
        deep: bool = False,
        rewrite: bool = False,
        conversation_history: list[dict] | None = None,
        fresh: bool = False,
        reuse: str | None = None,
    ) -> AsyncIterator[SearchEvent]:
        """Answer ``query``, from memory when the same question was answered before.

        ``fresh`` skips memory and replaces what was stored for the question. ``reuse`` is the id of
        a stored answer to show whatever its question or age.
        """
        start = time.monotonic()
        model = model_override or self.ollama.model
        original_query = query

        def elapsed_ms() -> int:
            return int((time.monotonic() - start) * 1000)

        def failed(message: str, error: str) -> tuple[SearchEvent, SearchEvent]:
            return (
                SearchEvent(EventType.STATUS, {"message": message}),
                SearchEvent(
                    EventType.DONE,
                    {"cache_hit": False, "error": error, "response_time_ms": elapsed_ms()},
                ),
            )

        # Everything downstream sees one self-contained question. That keeps a follow-up like "why?"
        # from being searched for literally, or stored where another conversation would find it.
        if conversation_history:
            yield SearchEvent(EventType.STATUS, {"message": "Reading the conversation..."})
            query = await self.standalone_question(query, conversation_history, model=model)
        if rewrite:
            yield SearchEvent(EventType.STATUS, {"message": "Optimizing query..."})
            query = await self.rewrite_query(query, model=model)
        if query != original_query:
            yield SearchEvent(
                EventType.STATUS, {"message": f"Rewritten: {query}", "rewritten": query}
            )

        # The web search starts alongside the memory lookup and is dropped on a hit.
        yield SearchEvent(EventType.STATUS, {"message": "Searching..."})
        search_task = asyncio.create_task(self._search_web(query, model))
        try:
            if reuse and (chosen := await self._stored(reuse)):
                async for event in self._answer_from_memory(query, chosen, model, elapsed_ms):
                    yield event
                return

            looked_up = CacheLookup(None, "") if fresh else await self._lookup(query)
            cached, near_miss = looked_up.entry, looked_up.near_miss
            if cached:
                objection = self._objection(cached, query, model_override)
                if not objection:
                    async for event in self._answer_from_memory(query, cached, model, elapsed_ms):
                        yield event
                    return
                near_miss = NearMiss(cached.query, cached.similarity, objection, cached.id)
            if near_miss:
                yield SearchEvent(EventType.CACHE, {"state": "near_miss", **near_miss._asdict()})

            yield SearchEvent(EventType.STATUS, {"message": "Searching web..."})
            try:
                terms, results = await search_task
            except Exception as e:
                reason = str(e) or type(e).__name__
                for event in failed(f"SearXNG error: {reason}", f"The web search failed: {reason}"):
                    yield event
                return
        finally:
            if not search_task.done():
                search_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await search_task

        refusing = list(self.searxng.unresponsive)
        found = {"message": f"Found {len(results)} results"}
        if terms != query:
            found["searched_for"] = terms
        yield SearchEvent(EventType.STATUS, found)
        if not results:
            # Without sources there is nothing to cite, and an answer from the model's own memory
            # would look exactly like a sourced one.
            detail = (
                f" Refusing or not responding: {', '.join(refusing)}. This usually passes within "
                "half an hour."
                if refusing
                else ""
            )
            for event in failed("No results", f"No search engine found anything.{detail}"):
                yield event
            return

        sources = [
            {"index": r.index, "title": r.title, "url": r.url, "snippet": r.snippet}
            for r in results
        ]
        for source in sources:
            yield SearchEvent(EventType.SOURCE, source)

        scraped_content: dict[str, str] = {}
        if deep:
            yield SearchEvent(EventType.STATUS, {"message": "Scraping pages for full content..."})
            scraped = await scrape_urls(
                [(r.url, r.snippet) for r in results[:_PAGES_READ]],
                max_concurrent=_PAGES_READ,
                budget_seconds=_READING_SECONDS,
            )
            scraped_content = {
                s.url: select_passages(s.content, terms, _CHARS_PER_PAGE)
                for s in scraped
                if s.success
            }
            success_count = sum(1 for s in scraped if s.success)
            yield SearchEvent(
                EventType.STATUS, {"message": f"Scraped {success_count}/{len(scraped)} pages"}
            )
        system, user = build_search_prompt(query, results, scraped_content, conversation_history)

        yield SearchEvent(EventType.STATUS, {"message": "Synthesizing answer..."})
        tokens: list[str] = []
        try:
            async for token in self.ollama.generate_stream(system, user, model=model):
                tokens.append(token)
                yield SearchEvent(EventType.TOKEN, {"content": token})
        except Exception as e:
            reason = str(e) or type(e).__name__
            for event in failed(f"LLM error: {reason}", reason):
                yield event
            return

        answer = "".join(tokens)
        took_ms = elapsed_ms()
        if not answer.strip():
            for event in failed("The model returned nothing", f"{model} returned an empty answer."):
                yield event
            return

        evidence = {r.index: scraped_content[r.url] for r in results if r.url in scraped_content}
        grounding = verify_grounding(answer, sources, evidence)
        yield SearchEvent(EventType.GROUNDING, grounding.to_event())

        # An answer that cites nothing is mostly the model saying it found nothing.
        entry_id = ""
        opening = re.split(r"(?<=[.!?])\s", answer.strip(), maxsplit=1)[0]
        if grounding.total_claims and not _FOUND_NOTHING_RE.search(opening):
            entry_id = await self._remember(
                query=query,
                answer=answer,
                # Kept so that a replayed answer is checked against the same text as the original
                sources=[
                    {**s, "evidence": scraped_content[s["url"]]}
                    if s["url"] in scraped_content
                    else s
                    for s in sources
                ],
                model_used=model,
                query_embedding=looked_up.embedding,
            )
        await self._record(query, cache_hit=False, elapsed_ms=took_ms, model=model)

        # Before DONE, because clients stop reading there
        suggestions = await self._suggest(query, answer, entry_id, model)
        if suggestions:
            yield SearchEvent(EventType.SUGGESTIONS, {"suggestions": suggestions})

        citations = len(cited_indices(answer))
        yield SearchEvent(
            EventType.DONE,
            {
                "cache_hit": False,
                "response_time_ms": took_ms,
                "sources_count": len(sources),
                "citations_used": citations,
                "citation_density": round(citations / len(sources), 2),
                "grounding_score": grounding.score,
                "grounding_label": grounding.label,
                "model": model,
                "engines_refusing": refusing,
            },
        )

    async def _answer_from_memory(
        self, query: str, cached: CacheEntry, model: str, elapsed_ms
    ) -> AsyncIterator[SearchEvent]:
        """Replay a stored answer as the same events a fresh one produces."""
        took_ms = elapsed_ms()
        created = cached.created_at.isoformat(timespec="seconds") if cached.created_at else None
        yield SearchEvent(
            EventType.CACHE,
            {
                "state": "hit",
                "query": cached.query,
                "similarity": cached.similarity,
                "created_at": f"{created}Z" if created else None,
                "hit_count": cached.hit_count + 1,
            },
        )
        try:
            await self.cache.count_hit(cached.id)
        except Exception as exc:
            logger.warning("Could not count the reuse: %s", exc)
        yield SearchEvent(
            EventType.STATUS, {"message": f"Cache hit ({cached.similarity:.2f} similarity)"}
        )
        evidence = {s["index"]: s["evidence"] for s in cached.sources if "evidence" in s}
        sources = [{k: v for k, v in s.items() if k != "evidence"} for s in cached.sources]
        for source in sources:
            yield SearchEvent(EventType.SOURCE, source)
        yield SearchEvent(EventType.TOKEN, {"content": cached.answer})
        yield SearchEvent(
            EventType.GROUNDING, verify_grounding(cached.answer, sources, evidence).to_event()
        )
        await self._record(query, cache_hit=True, elapsed_ms=took_ms, model=cached.model_used)

        suggestions = cached.suggestions or await self._suggest(
            query, cached.answer, cached.id, model
        )
        if suggestions:
            yield SearchEvent(EventType.SUGGESTIONS, {"suggestions": suggestions})
        yield SearchEvent(
            EventType.DONE,
            {
                "cache_hit": True,
                "similarity": cached.similarity,
                "response_time_ms": took_ms,
                "sources_count": len(cached.sources),
                "model": cached.model_used,
            },
        )
