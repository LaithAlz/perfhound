"""One streaming request against an OpenAI-compatible server, timed.

Definitions (all from the client's point of view):
  TTFT  time to first token: from the reference start time to the first chunk that
        carries actual text. Chat servers often send a first chunk containing only
        {"role": "assistant"} and no text; counting that would report a TTFT of ~0.
  ITL   inter-token latency: gaps between consecutive text chunks. A chunk can hold
        more than one token, so these are really inter-chunk gaps. We store the chunk
        count and the server-reported token count so the two can be compared.
  E2E   end to end: reference start to the last byte of the response.

The reference start time is normally when we sent the request. In open-loop mode it is
the time we *intended* to send it (see load.py: coordinated omission). The difference is
stored as send_lag_ms so client-side lag is visible instead of hidden.

Clock: time.perf_counter_ns(), which is monotonic. Wall-clock time (time.time) can jump
when the OS syncs with a time server, which would corrupt latencies.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import aiohttp


@dataclass
class RequestResult:
    idx: int
    warmup: bool
    scheduled_offset_ms: float | None = None
    send_lag_ms: float | None = None
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    n_chunks: int = 0
    itl_ms: list[float] = field(default_factory=list)
    error: str | None = None
    # Absolute perf_counter_ns timestamps, used to compute a run's measured wall time.
    start_ns: int = 0
    end_ns: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None and self.ttft_ms is not None


async def stream_chat(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    idx: int,
    warmup: bool,
    intended_start_ns: int | None = None,
    run_start_ns: int | None = None,
) -> RequestResult:
    result = RequestResult(idx=idx, warmup=warmup)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        # Without this the model may stop early, and output length (and therefore
        # throughput) would vary for reasons unrelated to performance.
        "ignore_eos": True,
    }

    send_ns = time.perf_counter_ns()
    ref_ns = intended_start_ns if intended_start_ns is not None else send_ns
    result.start_ns = ref_ns
    if intended_start_ns is not None:
        result.send_lag_ms = (send_ns - intended_start_ns) / 1e6
        if run_start_ns is not None:
            result.scheduled_offset_ms = (intended_start_ns - run_start_ns) / 1e6

    last_ns: int | None = None
    try:
        async with session.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
            if resp.status != 200:
                body = (await resp.text())[:300]
                result.error = f"HTTP {resp.status}: {body}"
                return result
            # Server-sent events: one "data: {...}" line per chunk, ending with "data: [DONE]".
            async for raw_line in resp.content:
                line = raw_line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                usage = chunk.get("usage")
                if usage:
                    result.prompt_tokens = usage.get("prompt_tokens")
                    result.output_tokens = usage.get("completion_tokens")
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if not text:
                        continue  # role-only or empty chunk: not a token
                    now = time.perf_counter_ns()
                    if last_ns is None:
                        result.ttft_ms = (now - ref_ns) / 1e6
                    else:
                        result.itl_ms.append((now - last_ns) / 1e6)
                    last_ns = now
                    result.n_chunks += 1
    except (aiohttp.ClientError, TimeoutError, json.JSONDecodeError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        result.end_ns = time.perf_counter_ns()
        result.e2e_ms = (result.end_ns - ref_ns) / 1e6

    if result.error is None and result.ttft_ms is None:
        result.error = "no content chunks received"
    return result


def make_session(timeout_s: float = 600.0) -> aiohttp.ClientSession:
    # limit=0 removes aiohttp's default cap of 100 open connections. With the cap, an
    # open-loop test would quietly queue requests inside the client, which is the same
    # coordinated-omission bug load.py exists to avoid.
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    return aiohttp.ClientSession(connector=connector, timeout=timeout)
