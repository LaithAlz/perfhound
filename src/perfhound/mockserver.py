"""A fake OpenAI-compatible streaming server with latencies we control.

Uses:
  1. Ground truth for the harness. If the server waits exactly ttft_ms before the first
     token, the harness should report about ttft_ms. Any difference is measurement error.
  2. The harness's own ceiling. With slots=0 (unlimited capacity) the server never
     queues, so if latency rises with load, the client is the bottleneck, not the server.
  3. Queueing demos. With slots=N, at most N requests are served at once and the rest
     wait, like a real server at capacity.
  4. Known differences. Run two mocks, one a few percent slower, and check that the
     A/B pipeline catches it. jitter_pct makes each delay wobble randomly (uniformly
     within +/- that percent) so the comparison isn't unrealistically clean.

Like real chat servers, it first sends a chunk containing only the role and no text.
"""

from __future__ import annotations

import asyncio
import json
import random

from aiohttp import web


def build_app(ttft_ms: float, itl_ms: float, slots: int = 0, jitter_pct: float = 0.0) -> web.Application:
    sem = asyncio.Semaphore(slots) if slots > 0 else None
    rng = random.Random()

    def wait(ms: float) -> float:
        return ms * (1 + rng.uniform(-jitter_pct, jitter_pct) / 100) / 1000

    def sse(obj: dict) -> bytes:
        return f"data: {json.dumps(obj)}\n\n".encode()

    async def chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        max_tokens = int(body.get("max_tokens", 16))
        prompt = body["messages"][-1]["content"]

        async def serve() -> web.StreamResponse:
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(sse({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}))
            await asyncio.sleep(wait(ttft_ms))
            for i in range(max_tokens):
                if i:
                    await asyncio.sleep(wait(itl_ms))
                await resp.write(sse({"choices": [{"index": 0, "delta": {"content": "tok "}}]}))
            usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": max_tokens}
            await resp.write(sse({"choices": [], "usage": usage}))
            await resp.write(b"data: [DONE]\n\n")
            return resp

        if sem is None:
            return await serve()
        async with sem:
            return await serve()

    async def version(_: web.Request) -> web.Response:
        return web.json_response({"version": "mock"})

    async def models(_: web.Request) -> web.Response:
        return web.json_response({"data": [{"id": "mock"}]})

    app = web.Application()
    app.add_routes(
        [
            web.post("/v1/chat/completions", chat),
            web.get("/version", version),
            web.get("/v1/models", models),
        ]
    )
    return app


def serve(port: int, ttft_ms: float, itl_ms: float, slots: int, jitter_pct: float = 0.0) -> None:
    web.run_app(build_app(ttft_ms, itl_ms, slots, jitter_pct), port=port, print=None)
