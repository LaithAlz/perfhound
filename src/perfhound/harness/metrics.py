"""Per-run summary metrics, computed from raw request results (warmup excluded).

Percentiles use numpy's default linear interpolation. With few samples, p99 is
essentially the maximum: with 40 requests, p99 is decided by the slowest one or two.
That is why n_ok is stored next to every summary.
"""

from __future__ import annotations

import numpy as np

from perfhound.harness.client import RequestResult


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def summarize(
    results: list[RequestResult],
    wall_s: float,
    slo_ttft_ms: float | None = None,
    slo_tpot_ms: float | None = None,
    requested_tokens: int | None = None,
) -> dict[str, float]:
    measured = [r for r in results if not r.warmup]
    ok = [r for r in measured if r.ok]
    m: dict[str, float] = {
        "n_requests": float(len(measured)),
        "n_ok": float(len(ok)),
        "error_rate": (len(measured) - len(ok)) / len(measured) if measured else 0.0,
        "wall_s": wall_s,
    }
    if not ok:
        return m

    ttft = [r.ttft_ms for r in ok]
    e2e = [r.e2e_ms for r in ok]
    # TPOT, time per output token: the decode-phase speed of one request.
    tpot = [
        (r.e2e_ms - r.ttft_ms) / (r.output_tokens - 1)
        for r in ok
        if r.output_tokens and r.output_tokens > 1
    ]
    itl = [gap for r in ok for gap in r.itl_ms]
    out_tokens = sum(r.output_tokens or 0 for r in ok)
    chunks = sum(r.n_chunks for r in ok)

    for name, vals in (("ttft", ttft), ("e2e", e2e), ("tpot", tpot), ("itl", itl)):
        if vals:
            m[f"{name}_mean_ms"] = float(np.mean(vals))
            for q in (50, 90, 99):
                m[f"{name}_p{q}_ms"] = _pct(vals, q)

    if wall_s > 0:
        m["req_s"] = len(ok) / wall_s
        m["output_tok_s"] = out_tokens / wall_s
    if chunks:
        m["tokens_per_chunk"] = out_tokens / chunks
    # Validity check: did the server honor the requested output length? If a server
    # ignores ignore_eos, outputs get shorter and throughput comparisons become invalid.
    if requested_tokens:
        m["output_len_ok_frac"] = sum(1 for r in ok if r.output_tokens == requested_tokens) / len(ok)

    # Goodput: requests per second that met the latency target, not just finished.
    if slo_ttft_ms is not None or slo_tpot_ms is not None:
        def meets(r: RequestResult) -> bool:
            if slo_ttft_ms is not None and r.ttft_ms > slo_ttft_ms:
                return False
            if slo_tpot_ms is not None and r.output_tokens and r.output_tokens > 1:
                if (r.e2e_ms - r.ttft_ms) / (r.output_tokens - 1) > slo_tpot_ms:
                    return False
            return True

        good = sum(1 for r in ok if meets(r))
        m["slo_attainment"] = good / len(ok)
        if wall_s > 0:
            m["goodput_req_s"] = good / wall_s

    lags = [r.send_lag_ms for r in measured if r.send_lag_ms is not None]
    if lags:
        m["send_lag_p99_ms"] = _pct(lags, 99)
    return m
