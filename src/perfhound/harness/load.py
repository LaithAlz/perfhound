"""Load generators: closed loop and open loop.

Closed loop (fixed concurrency N): N workers, each sends its next request only after its
previous one finishes. Good for finding capacity ("how much throughput at N users?").
Flaw: when the server slows down, the client automatically sends less, so the slowdown
partly hides itself. This is called coordinated omission.

Open loop (fixed arrival rate): requests arrive on a schedule (Poisson process, like
independent users) whether or not earlier ones finished. If the server cannot keep up, a
queue builds and latency climbs, which is what real users would see. Latency is measured
from the *scheduled* arrival time, so client-side lag is counted, not hidden.

Both modes run a warmup phase first (results kept but flagged) so model loading and
first-request effects do not land in the measured numbers.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import aiohttp

from perfhound.harness.client import RequestResult, stream_chat


@dataclass
class PhaseResult:
    results: list[RequestResult]
    wall_s: float  # measured phase only: first send to last completion


async def _warmup(session, base_url, model, prompts, max_tokens, concurrency) -> list[RequestResult]:
    if not prompts:
        return []
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(i: int, prompt: str) -> RequestResult:
        async with sem:
            return await stream_chat(session, base_url, model, prompt, max_tokens, idx=i, warmup=True)

    return list(await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts))))


def _wall(results: list[RequestResult]) -> float:
    if not results:
        return 0.0
    return (max(r.end_ns for r in results) - min(r.start_ns for r in results)) / 1e9


async def run_closed(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    concurrency: int,
    warmup: int,
) -> PhaseResult:
    warm = await _warmup(session, base_url, model, prompts[:warmup], max_tokens, concurrency)
    measured_prompts = list(enumerate(prompts[warmup:], start=warmup))
    queue: asyncio.Queue = asyncio.Queue()
    for item in measured_prompts:
        queue.put_nowait(item)
    results: list[RequestResult] = []

    async def worker() -> None:
        while True:
            try:
                i, prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results.append(
                await stream_chat(session, base_url, model, prompt, max_tokens, idx=i, warmup=False)
            )

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    results.sort(key=lambda r: r.idx)
    return PhaseResult(results=warm + results, wall_s=_wall(results))


def poisson_offsets(n: int, rate_per_s: float, seed: int) -> list[float]:
    """Arrival times (seconds from start) of a Poisson process: exponential gaps."""
    rng = random.Random(seed)
    t, offsets = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate_per_s)
        offsets.append(t)
    return offsets


async def run_open(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    rate_per_s: float,
    warmup: int,
    seed: int,
) -> PhaseResult:
    warm = await _warmup(session, base_url, model, prompts[:warmup], max_tokens, concurrency=1)
    measured_prompts = prompts[warmup:]
    offsets = poisson_offsets(len(measured_prompts), rate_per_s, seed)
    run_start_ns = time.perf_counter_ns()

    async def one(k: int, prompt: str) -> RequestResult:
        intended_ns = run_start_ns + int(offsets[k] * 1e9)
        delay = (intended_ns - time.perf_counter_ns()) / 1e9
        if delay > 0:
            await asyncio.sleep(delay)
        return await stream_chat(
            session,
            base_url,
            model,
            prompt,
            max_tokens,
            idx=warmup + k,
            warmup=False,
            intended_start_ns=intended_ns,
            run_start_ns=run_start_ns,
        )

    results = list(await asyncio.gather(*(one(k, p) for k, p in enumerate(measured_prompts))))
    return PhaseResult(results=warm + results, wall_s=_wall(results))
