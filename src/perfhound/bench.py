"""Run a benchmark plan and store every run.

A plan is: repeats x load points (concurrency levels or arrival rates). Within each
repeat the load points run in a shuffled order (seeded, so reproducible). If the machine
drifts over time (it heats up, a background job starts), the drift is spread across all
load points instead of always landing on whichever one runs last.
"""

from __future__ import annotations

import asyncio
import os
import random
import secrets
import subprocess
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
    allow_busy: bool = False  # skip the quiet-machine check
    max_load: float | None = None  # busy threshold; default = number of performance cores


class BusyMachineError(RuntimeError):
    pass


def ensure_quiet(plan: Plan, machine: dict) -> None:
    """Refuse to start an experiment on a busy machine.

    Why: other programs compete for the CPU and their activity comes and goes, so
    they add noise and drift that look like performance changes. (We learned this
    the hard way: the first noise study ran at load average 9 to 47 because of
    background Docker containers.)

    "Busy" = 1-minute load average above the number of performance cores (4 on the
    M5). Checked once, before the experiment starts. Not before every run: the load
    average is a 1-minute average that also counts the server we are measuring, so
    right after a run it is high because of our own test.
    """
    if plan.allow_busy:
        return
    limit = plan.max_load or machine.get("perf_cores") or machine.get("logical_cpus") or 4
    load = os.getloadavg()[0]
    if load > limit:
        raise BusyMachineError(
            f"machine is busy: load average {load:.1f} is above {limit:g}. Other programs would add "
            f"noise to the measurements.\nBusiest processes right now:\n{_top_processes()}\n"
            f"Quit them and wait a minute, or pass --allow-busy to measure anyway."
        )


def _top_processes(n: int = 5) -> str:
    try:
        out = subprocess.run(["ps", "-Ao", "pcpu,comm", "-r"], capture_output=True, text=True, timeout=5).stdout
        return "\n".join("  " + line.strip() for line in out.splitlines()[1 : n + 1])
    except (OSError, subprocess.SubprocessError):
        return "  (could not list processes)"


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


@dataclass
class _Target:
    """One server being measured, and what we know about it."""

    url: str
    info: dict
    model: str
    subject: str


async def _target(session: aiohttp.ClientSession, url: str, plan: Plan, subject: str | None) -> _Target:
    info = await server_info(session, url)
    model = plan.model or (info.get("models") or ["default"])[0]
    return _Target(url, info, model, subject or derive_subject(info))


async def _run_once(
    session: aiohttp.ClientSession,
    conn,
    plan: Plan,
    target: _Target,
    point: float,
    repeat: int,
    ids: tuple[int, int],
    extra_env: dict | None = None,
    log=print,
) -> tuple[int, dict]:
    """Measure one run at one load point, store it, and return (run id, summary metrics)."""
    machine_id, experiment_id = ids
    config = {
        "mode": plan.mode,
        "concurrency" if plan.mode == "closed" else "rate_per_s": point,
        "model": target.model,
        "requests": plan.requests,
        "warmup": plan.warmup,
        "input_words": plan.input_words,
        "output_tokens": plan.output_tokens,
        "seed": plan.seed,
        "slo_ttft_ms": plan.slo_ttft_ms,
        "slo_tpot_ms": plan.slo_tpot_ms,
    }
    env = volatile_env() | {"server": target.info} | (extra_env or {})
    prompts = make_prompts(
        plan.warmup + plan.requests,
        plan.input_words,
        seed=plan.seed,
        nonce_seed=secrets.randbits(64),  # fresh per run: no cross-run cache hits
    )
    started = datetime.now(timezone.utc)
    if plan.mode == "closed":
        phase = await run_closed(
            session, target.url, target.model, prompts, plan.output_tokens,
            concurrency=int(point), warmup=plan.warmup,
        )
    else:
        phase = await run_open(
            session, target.url, target.model, prompts, plan.output_tokens,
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
            subject=target.subject,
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
    log(
        f"run {run_id}  {target.subject}  repeat {repeat + 1}/{plan.repeats}  {plan.mode}={point:g}  "
        f"ok {metrics['n_ok']:.0f}/{metrics['n_requests']:.0f}  "
        f"ttft p50 {metrics.get('ttft_p50_ms', float('nan')):.1f} ms  "
        f"tpot p50 {metrics.get('tpot_p50_ms', float('nan')):.2f} ms  "
        f"{metrics.get('output_tok_s', float('nan')):.0f} tok/s"
    )
    if plan.cooldown_s:
        await asyncio.sleep(plan.cooldown_s)
    return run_id, metrics


async def execute(plan: Plan, log=print) -> list[int]:
    ensure_quiet(plan, machine_info())
    run_ids: list[int] = []
    async with make_session() as session:
        target = await _target(session, plan.base_url, plan, plan.subject)
        with db.connect() as conn:
            ids = (db.upsert_machine(conn, machine_info()),
                   db.get_or_create_experiment(conn, plan.experiment, plan.kind))
            order_rng = random.Random(plan.seed)
            for repeat in range(plan.repeats):
                points = list(plan.load_points)
                order_rng.shuffle(points)
                for point in points:
                    run_id, _ = await _run_once(session, conn, plan, target, point, repeat, ids, log=log)
                    run_ids.append(run_id)
    return run_ids


async def execute_ab(
    plan: Plan,
    b_url: str,
    a_subject: str | None = None,
    b_subject: str | None = None,
    log=print,
    after_round=None,
) -> dict[float, dict[str, list[dict]]]:
    """Measure two servers, A (plan.base_url) and B (b_url), taking turns.

    Each round, at each load point, a coin flip decides whether A or B goes first.
    If the machine drifts (heats up, a background job starts), neither side
    consistently gets the earlier, cooler slot, so drift can't pose as a difference
    between A and B. Rounds = plan.repeats.

    after_round(out) is called after each round; if it returns True, we stop early.
    That's how "run until clear" plugs in (see adaptive.py).

    Returns {load point: {"A": [metrics per run], "B": [...]}} for comparing.
    """
    ensure_quiet(plan, machine_info())
    out: dict[float, dict[str, list[dict]]] = {p: {"A": [], "B": []} for p in plan.load_points}
    async with make_session() as session:
        targets = {
            "A": await _target(session, plan.base_url, plan, a_subject),
            "B": await _target(session, b_url, plan, b_subject),
        }
        if targets["A"].subject == targets["B"].subject:
            # Same server software on both sides (e.g. two mocks): label them apart.
            for arm, t in targets.items():
                t.subject = f"{t.subject} [{arm}]"
        with db.connect() as conn:
            ids = (db.upsert_machine(conn, machine_info()),
                   db.get_or_create_experiment(conn, plan.experiment, "ab"))
            coin = random.Random(plan.seed)
            for repeat in range(plan.repeats):
                points = list(plan.load_points)
                coin.shuffle(points)
                for point in points:
                    order = ["A", "B"] if coin.random() < 0.5 else ["B", "A"]
                    for position, arm in enumerate(order):
                        _, metrics = await _run_once(
                            session, conn, plan, targets[arm], point, repeat, ids,
                            extra_env={"ab_arm": arm, "ab_went_first": position == 0}, log=log,
                        )
                        out[point][arm].append(metrics)
                if after_round is not None and after_round(out):
                    break
    return out


def plan_dict(plan: Plan) -> dict:
    return asdict(plan)
