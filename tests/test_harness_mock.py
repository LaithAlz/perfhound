"""The harness, measured against a server whose latencies we know."""

import asyncio

import numpy as np
from aiohttp import web

from perfhound.harness.client import make_session, stream_chat
from perfhound.harness.load import run_closed, run_open
from perfhound.harness.metrics import summarize
from perfhound.mockserver import build_app


async def _start(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_ttft_and_itl_match_ground_truth():
    """Server waits 50 ms before the first token, then 10 ms between tokens."""

    async def go():
        runner, url = await _start(build_app(ttft_ms=50, itl_ms=10))
        try:
            async with make_session() as session:
                results = [
                    await stream_chat(session, url, "mock", "hello world", 20, idx=i, warmup=False)
                    for i in range(5)
                ]
        finally:
            await runner.cleanup()
        return results

    results = asyncio.run(go())
    for r in results:
        assert r.ok, r.error
        # The role-only first chunk arrives at ~0 ms. If it were counted, TTFT would be ~0.
        assert 49 <= r.ttft_ms <= 70, r.ttft_ms
        assert r.output_tokens == 20
        assert r.n_chunks == 20
        assert len(r.itl_ms) == 19
        assert 9 <= float(np.median(r.itl_ms)) <= 16


def test_closed_loop_hides_overload_open_loop_shows_it():
    """Coordinated omission, demonstrated.

    The server handles one request at a time and each takes ~30 ms, so capacity is about
    33 requests/s. Closed loop at concurrency 1 never asks for more than the server can
    give, so latency looks flat. Open loop at 60 requests/s (about 2x capacity) keeps
    arriving on schedule, a queue builds, and latency measured from the scheduled
    arrival time grows. Same server, very different story.
    """

    async def go():
        runner, url = await _start(build_app(ttft_ms=10, itl_ms=2, slots=1))
        prompts = [f"p{i}" for i in range(40)]
        try:
            async with make_session() as session:
                closed = await run_closed(session, url, "mock", prompts, 10, concurrency=1, warmup=0)
                opened = await run_open(session, url, "mock", prompts, 10, rate_per_s=60, warmup=0, seed=1)
        finally:
            await runner.cleanup()
        return closed, opened

    closed, opened = asyncio.run(go())
    closed_p99 = summarize(closed.results, closed.wall_s)["e2e_p99_ms"]
    open_p99 = summarize(opened.results, opened.wall_s)["e2e_p99_ms"]
    # One request takes about 28 ms (10 ms + 9 gaps of 2 ms). The closed-loop bound is loose
    # because a busy laptop (the full suite runs heavy tests alongside) adds delay; it only
    # guards against the queue leaking into closed mode. The real claim is the ratio: open
    # mode's queue makes p99 many times worse (about 17x when quiet).
    assert closed_p99 < 120, closed_p99
    assert open_p99 > 3 * closed_p99, (closed_p99, open_p99)


def test_server_error_is_recorded_not_raised():
    async def go():
        app = web.Application()

        async def boom(_):
            return web.Response(status=503, text="overloaded")

        app.router.add_post("/v1/chat/completions", boom)
        runner, url = await _start(app)
        try:
            async with make_session() as session:
                return await stream_chat(session, url, "m", "x", 5, idx=0, warmup=False)
        finally:
            await runner.cleanup()

    r = asyncio.run(go())
    assert not r.ok
    assert r.error.startswith("HTTP 503")
