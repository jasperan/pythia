"""What the search orchestrator remembers, and what it must not."""

import asyncio
from unittest.mock import AsyncMock

from pythia.server.oracle_cache import CacheEntry, CacheLookup, NearMiss
from pythia.server.search import EventType, SearchOrchestrator
from pythia.server.searxng import SearchResult

RESULT = SearchResult(index=1, title="Delphi", url="https://delphi.example", snippet="An oracle.")


def _orchestrator(*, lookup=None, results=(RESULT,), reworded="", answer="It was an oracle [1]."):
    llm = AsyncMock()
    llm.model = "test-model"
    llm.generate = AsyncMock(return_value=reworded)
    llm.generate_suggestions = AsyncMock(return_value=["Who was the Pythia?"])

    async def stream(system, user, model=None):
        yield answer

    llm.generate_stream = stream
    cache = AsyncMock()
    cache.lookup = AsyncMock(return_value=lookup or CacheLookup(None, "[0.1]"))
    cache.store = AsyncMock(return_value="ab12")
    searxng = AsyncMock()
    searxng.search = AsyncMock(return_value=list(results))
    searxng.unresponsive = ["brave (too many requests)"]
    return SearchOrchestrator(ollama=llm, cache=cache, searxng=searxng)


async def _run(orchestrator, query, **options):
    events = [event async for event in orchestrator.search(query, **options)]
    assert events[-1].event_type == EventType.DONE
    return events, events[-1].data


async def test_an_unreachable_database_does_not_stop_an_answer():
    orch = _orchestrator()
    for method in ("lookup", "store", "record_search", "attach_suggestions"):
        setattr(orch.cache, method, AsyncMock(side_effect=ConnectionError("no listener")))
    events, done = await _run(orch, "What was Delphi?")
    assert "error" not in done
    assert any(e.event_type == EventType.TOKEN for e in events)


async def test_no_results_is_an_error_and_is_not_remembered():
    """The model used to answer from its own memory here, and that answer was cached for good."""
    orch = _orchestrator(results=())
    events, done = await _run(orch, "zxqv")
    assert "brave (too many requests)" in done["error"]
    assert not any(e.event_type == EventType.TOKEN for e in events)
    orch.cache.store.assert_not_called()


async def test_follow_up_is_searched_and_remembered_as_a_standalone_question():
    """Stored as typed, "and when did it close?" would answer that question in any conversation."""
    orch = _orchestrator(reworded="When did the oracle of Delphi close?")
    history = [
        {"role": "user", "content": "What was Delphi?"},
        {"role": "assistant", "content": "An oracle."},
    ]
    prompts = []
    answer = orch.ollama.generate_stream

    def stream(system, user, model=None):
        prompts.append(user)
        return answer(system, user, model)

    orch.ollama.generate_stream = stream
    await _run(orch, "and when did it close?", conversation_history=history)
    assert "ASSISTANT: An oracle." in prompts[0]
    standalone = "When did the oracle of Delphi close?"
    orch.cache.lookup.assert_called_once_with(standalone)
    orch.searxng.search.assert_called_once_with(standalone)
    assert orch.cache.store.call_args.kwargs["query"] == standalone


async def test_near_miss_is_reported_and_answered_from_the_web():
    near_miss = NearMiss("What is new in Python 3.12?", 0.97, "it asks about 3.12, not 3.13")
    orch = _orchestrator(lookup=CacheLookup(None, "[0.1]", near_miss))
    events, done = await _run(orch, "What is new in Python 3.13?")
    cache_event = next(e for e in events if e.event_type == EventType.CACHE)
    assert cache_event.data["state"] == "near_miss"
    assert cache_event.data["reason"] == near_miss.reason
    assert done["cache_hit"] is False


async def test_hit_with_stored_suggestions_needs_no_llm_and_hides_page_text():
    entry = CacheEntry(
        query="What was Delphi?",
        answer="It had 38 steps [1].",
        sources=[
            {"index": 1, "title": "T", "url": "u", "snippet": "s", "evidence": "had 38 steps"}
        ],
        model_used="m",
        suggestions=["Who was the Pythia?"],
    )
    orch = _orchestrator(lookup=CacheLookup(entry, "[0.1]"))
    events, done = await _run(orch, "what was delphi")
    assert done["cache_hit"] is True
    orch.ollama.generate_suggestions.assert_not_called()
    data = {e.event_type: e.data for e in events}
    assert "evidence" not in data[EventType.SOURCE]
    assert data[EventType.GROUNDING]["grounded_claims"] == 1


async def test_fresh_skips_memory_and_replaces_it():
    orch = _orchestrator()
    await _run(orch, "What was Delphi?", fresh=True)
    orch.cache.lookup.assert_not_called()
    orch.cache.store.assert_called_once()


async def test_a_client_that_leaves_cancels_the_web_search():
    search_started, search_cancelled = asyncio.Event(), asyncio.Event()

    async def slow_search(query):
        search_started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            search_cancelled.set()
            raise

    orch = _orchestrator()
    orch.searxng.search = slow_search
    stream = orch.search("What was Delphi?")
    client = asyncio.create_task(_drain(stream))
    await asyncio.wait_for(search_started.wait(), 1)
    client.cancel()
    await asyncio.gather(client, return_exceptions=True)
    assert search_cancelled.is_set()


async def _drain(stream):
    async for _ in stream:
        pass


async def test_a_stored_answer_can_be_asked_for_by_id():
    entry = CacheEntry("What was Delphi?", "An oracle [1].", [], "m", id="ab" * 16)
    orch = _orchestrator()
    orch.cache.get_entry = AsyncMock(return_value=entry)
    events, done = await _run(orch, "Delphi?", reuse=entry.id)
    assert done["cache_hit"] is True
    orch.cache.lookup.assert_not_called()

    orch.cache.get_entry = AsyncMock(return_value=None)
    _, done = await _run(orch, "Delphi?", reuse=entry.id)
    assert done["cache_hit"] is False


async def test_a_long_question_is_searched_for_by_its_gist_and_remembered_whole():
    orch = _orchestrator(reworded="electric vs gas deck oven running cost")
    question = "I run a small bakery by the sea and my oven is dying. " * 8 + "Electric or gas?"
    events, _ = await _run(orch, question)
    orch.searxng.search.assert_called_once_with("electric vs gas deck oven running cost")
    orch.cache.lookup.assert_called_once_with(question)
    assert orch.cache.store.call_args.kwargs["query"] == question
    assert any(e.data.get("searched_for") == orch.ollama.generate.return_value for e in events)


async def test_an_answer_that_opens_with_finding_nothing_is_not_remembered():
    orch = _orchestrator(answer="I found nothing on its cost. The site is in Greece [1].")
    await _run(orch, "What did Delphi cost?")
    orch.cache.store.assert_not_called()

    orch = _orchestrator(answer="It was an oracle [1]. I found nothing on its cost.")
    await _run(orch, "What was Delphi?")
    orch.cache.store.assert_called_once()
