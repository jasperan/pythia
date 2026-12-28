"""Background research runs."""

import asyncio

import pytest

from pythia.server.runs import RunRegistry


async def collect(run):
    return [event["n"] async for event in run.follow()]


async def test_everyone_sees_every_event_whenever_they_join():
    gate = asyncio.Event()

    async def stream():
        yield {"n": 1}
        yield {"n": 2}
        await gate.wait()
        yield {"n": 3}

    run = RunRegistry().start("q", stream())
    early = asyncio.create_task(collect(run))
    while len(run.events) < 2:
        await asyncio.sleep(0)
    late = asyncio.create_task(collect(run))
    left = asyncio.create_task(collect(run))
    await asyncio.sleep(0)
    left.cancel()
    gate.set()
    async with asyncio.timeout(2):
        assert await early == await late == await collect(run) == [1, 2, 3]
        with pytest.raises(asyncio.CancelledError):
            await left


async def test_cancelling_ends_the_run_for_its_followers():
    async def stream():
        yield {"n": 1}
        await asyncio.Event().wait()

    runs = RunRegistry()
    run = runs.start("q", stream())
    follower = asyncio.create_task(collect(run))
    while not run.events:
        await asyncio.sleep(0)
    async with asyncio.timeout(2):
        await runs.cancel(run)
        await follower
    assert run.finished
