"""Research that outlives the page that started it.

Deep research takes minutes, and a request that streams it dies with the browser tab. A background
run is a task that records its events, so any number of clients can attach, leave and come back.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_KEEP_FINISHED = 20


@dataclass
class ResearchRun:
    """One background research session and every event it has produced."""

    query: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: float = field(default_factory=time.time)
    events: list[dict] = field(default_factory=list)
    finished: bool = False
    task: asyncio.Task | None = None
    _changed: asyncio.Condition = field(default_factory=asyncio.Condition)

    def describe(self) -> dict:
        return {
            "id": self.id,
            "query": self.query,
            "started_at": self.started_at,
            "finished": self.finished,
            "elapsed_ms": int((time.time() - self.started_at) * 1000),
        }

    async def _publish(self, event: dict | None) -> None:
        async with self._changed:
            if event is None:
                self.finished = True
            else:
                self.events.append(event)
            self._changed.notify_all()

    async def _consume(self, stream: AsyncIterator[dict]) -> None:
        try:
            async for event in stream:
                await self._publish(event)
        finally:
            await self._publish(None)

    async def follow(self) -> AsyncIterator[dict]:
        """Replay everything so far, then stream live until the run ends."""
        position = 0
        while True:
            async with self._changed:
                await self._changed.wait_for(lambda: len(self.events) > position or self.finished)
                pending = self.events[position:]
            for event in pending:
                yield event
            position += len(pending)
            if self.finished and position == len(self.events):
                return


class RunRegistry:
    def __init__(self):
        self._runs: dict[str, ResearchRun] = {}

    def start(self, query: str, stream: AsyncIterator[dict]) -> ResearchRun:
        run = ResearchRun(query)
        run.task = asyncio.create_task(run._consume(stream))
        self._runs[run.id] = run
        finished = [r.id for r in self._runs.values() if r.finished]
        for run_id in finished[:-_KEEP_FINISHED]:
            del self._runs[run_id]
        return run

    def get(self, run_id: str) -> ResearchRun | None:
        return self._runs.get(run_id)

    def active(self) -> list[ResearchRun]:
        return [r for r in self._runs.values() if not r.finished]

    async def cancel(self, run: ResearchRun) -> None:
        if run.task and not run.task.done():
            run.task.cancel()
            await asyncio.gather(run.task, return_exceptions=True)

    async def close(self) -> None:
        for run in self.active():
            await self.cancel(run)
