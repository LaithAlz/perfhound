"""Run a benchmark plan and store every run.

A plan is: repeats x load points (concurrency levels or arrival rates). Within each
repeat the load points run in a shuffled order (seeded, so reproducible). If the machine
drifts over time (it heats up, a background job starts), the drift is spread across all
load points instead of always landing on whichever one runs last.
"""

from __future__ import annotations

import asyncio
import random
import secrets
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import aiohttp

from perfhound import db
from perfhound.fingerprint import machine_info, volatile_env
from perfhound.harness.client import make_session
from perfhound.harness.load import run_closed, run_open
from perfhound.harness.metrics import summarize
from perfhound.harness.prompts import make_prompts


@dataclass
class Plan:
    base_url: str
    experiment: str
    kind: str = "sweep"
    model: str | None = None
    subject: str | None = None
    mode: str = "closed"  # 'closed' (concurrency) or 'open' (arrival rate)
    load_points: tuple[float, ...] = (1,)
    repeats: int = 1
    requests: int = 32
    warmup: int = 4
    input_words: int = 200
    output_tokens: int = 128
    seed: int = 0
    slo_ttft_ms: float | None = None
    slo_tpot_ms: float | None = None
    cooldown_s: float = 0.0


async def _get_json(session: aiohttp.ClientSession, url: str) -> dict | None:
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status == 200:
                return await resp.json(content_type=None)
    except (aiohttp.ClientError, TimeoutError, ValueError):
        pass
    return None


async def server_info(session: aiohttp.ClientSession, base_url: str) -> dict:
    """Whatever the server says about itself. llama.cpp exposes /props, vLLM /version."""
    info: dict = {}
    props = await _get_json(session, f"{base_url}/props")
    if props:
        props.pop("chat_template", None)  # long and irrelevant
        info["props"] = props
    version = await _get_json(session, f"{base_url}/version")
    if version:
        info["version"] = version
    models = await _get_json(session, f"{base_url}/v1/models")
    if models:
        info["models"] = [m.get("id") for m in models.get("data", [])]
    return info


def derive_subject(info: dict) -> str:
    props = info.get("props") or {}
    if props.get("build_info"):
        return f"llama.cpp@{props['build_info']}"
    version = (info.get("version") or {}).get("version")
    return f"server@{version}" if version else "unknown"


async def execute(plan: Plan, log=print) -> list[int]:
    machine = machine_info()
    run_ids: list[int] = []
    async with make_session() as session:
        info = await server_info(session, plan.base_url)
        model = plan.model or (info.get("models") or ["default"])[0]
        subject = plan.subject or derive_subject(info)
        with db.connect() as conn:
            machine_id = db.upsert_machine(conn, machine)
            experiment_id = db.get_or_create_experiment(conn, plan.experiment, plan.kind)
            order_rng = random.Random(plan.seed)
            for repeat in range(plan.repeats):
                points = list(plan.load_points)
                order_rng.shuffle(points)
                for point in points:
                    config = {
                        "mode": plan.mode,
                        "concurrency" if plan.mode == "closed" else "rate_per_s": point,
                        "model": model,
                        "requests": plan.requests,
                        "warmup": plan.warmup,
                        "input_words": plan.input_words,
                        "output_tokens": plan.output_tokens,
                        "seed": plan.seed,
                        "slo_ttft_ms": plan.slo_ttft_ms,
                        "slo_tpot_ms": plan.slo_tpot_ms,
                    }
                    env = volatile_env() | {"server": info}
                    prompts = make_prompts(
                        plan.warmup + plan.requests,
                        plan.input_words,
                        seed=plan.seed,
                        nonce_seed=secrets.randbits(64),  # fresh per run: no cross-run cache hits
                    )
                    started = datetime.now(timezone.utc)
                    if plan.mode == "closed":
                        phase = await run_closed(
                            session, plan.base_url, model, prompts, plan.output_tokens,
                            concurrency=int(point), warmup=plan.warmup,
                        )
                    else:
                        phase = await run_open(
                            session, plan.base_url, model, prompts, plan.output_tokens,
                            rate_per_s=float(point), warmup=plan.warmup, seed=plan.seed + repeat,
                        )
                    finished = datetime.now(timezone.utc)
                    metrics = summarize(
                        phase.results, phase.wall_s, plan.slo_ttft_ms, plan.slo_tpot_ms,
                        requested_tokens=plan.output_tokens,
                    )
                    if metrics.get("output_len_ok_frac", 1.0) < 1.0:
                        log(f"WARNING: only {metrics['output_len_ok_frac']:.0%} of requests produced "
                            f"{plan.output_tokens} tokens; the server may be ignoring ignore_eos")
                    run_id = db.save_inference_run(
                        conn,
                        db.RunRecord(
                            experiment_id=experiment_id,
                            machine_id=machine_id,
                            workload="inference",
                            subject=subject,
                            config=config,
                            env=env,
                            repeat_idx=repeat,
                            started_at=started,
                            finished_at=finished,
                            wall_s=phase.wall_s,
                        ),
                        phase.results,
                        metrics,
                    )
                    run_ids.append(run_id)
                    log(
                        f"run {run_id}  repeat {repeat + 1}/{plan.repeats}  {plan.mode}={point:g}  "
                        f"ok {metrics['n_ok']:.0f}/{metrics['n_requests']:.0f}  "
                        f"ttft p50 {metrics.get('ttft_p50_ms', float('nan')):.1f} ms  "
                        f"tpot p50 {metrics.get('tpot_p50_ms', float('nan')):.2f} ms  "
                        f"{metrics.get('output_tok_s', float('nan')):.0f} tok/s"
                    )
                    if plan.cooldown_s:
                        await asyncio.sleep(plan.cooldown_s)
    return run_ids


def plan_dict(plan: Plan) -> dict:
    return asdict(plan)
