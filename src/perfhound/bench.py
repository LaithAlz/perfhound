"""Run a benchmark plan and store every run.

A plan is: repeats x load points (concurrency levels or arrival rates). Within each
repeat the load points run in a shuffled order (seeded, so reproducible). If the machine
drifts over time (it heats up, a background job starts), the drift is spread across all
load points instead of always landing on whichever one runs last.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import secrets
import subprocess
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import aiohttp

from perfhound import db
from perfhound.fingerprint import machine_info, volatile_env
from perfhound.harness.client import make_session
from perfhound.harness.load import run_closed, run_open
from perfhound.harness.metrics import summarize
from perfhound.harness.prompts import make_prompts
from perfhound.store import PostgresStore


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
    allow_busy: bool = False  # skip the load check
    allow_battery: bool = False  # skip the on-battery check
    allow_low_power: bool = False  # skip the Low Power Mode check
    max_load: float | None = None  # busy threshold; default = number of performance cores
    max_gpu_util: float = 10.0  # on a GPU machine: busy if utilization stays above this %
    soak: bool = False  # warm up with throwaway runs until steady before measuring
    soak_min_s: float = 600.0  # always warm up at least this long (see _soak)
    soak_max_s: float = 1500.0  # give up waiting after this long (and say so)
    soak_tolerance_pct: float = 5.0  # see steady.py
    soak_gpu_window_s: float = 60.0  # GPU: settled when temperature rose < 1°C over this long


class BusyMachineError(RuntimeError):
    pass


def ensure_quiet(plan: Plan, machine: dict, env: dict | None = None) -> None:
    """Refuse to start an experiment when the machine isn't in a fair state to measure.

    Three checks, each with its own override flag:

    busy         On a GPU machine: the GPU is already doing work (utilization above
                 max_gpu_util% in all of 3 readings, half a second apart). The server
                 under test is already running but idle, so it reads about 0%; in A/B
                 there are two of them, so "no other GPU programs" would be wrong.
                 The CPU load average is not checked there: on a cloud host (Modal) it
                 counts other customers' work, which we can neither see nor stop. It is
                 still recorded on every run.
                 Elsewhere (the Mac): 1-minute load average above the number of
                 performance cores (4 on the M5). Other programs compete for the CPU and
                 come and go, adding noise and drift. (Study 1 ran at load 9 to 47
                 because of Docker.)
    battery      On battery, macOS may slow the chip to save power.
    low power    Low Power Mode deliberately slows the chip. (Study 2 ran on battery
                 with Low Power Mode on: 20% slower and noisier.)

    The harness recorded all three on every run from the start; the lesson was that
    a condition that can corrupt results must be checked, not just recorded.

    Checked once, before the experiment starts. Not before every run: the load average
    is a 1-minute average that also counts the server we are measuring, so right after
    a run it is high because of our own test.
    """
    env = volatile_env() if env is None else env
    problems = []
    if not plan.allow_busy and machine.get("gpus"):
        readings = _gpu_utilization()
        if readings and min(readings) > plan.max_gpu_util:
            problems.append(
                f"GPU is busy: utilization {readings}% is above {plan.max_gpu_util:g}% "
                f"(--allow-busy to ignore).\n  Programs on the GPU:\n{_gpu_processes()}"
            )
    elif not plan.allow_busy:
        limit = plan.max_load or machine.get("perf_cores") or machine.get("logical_cpus") or 4
        load = os.getloadavg()[0]
        if load > limit:
            problems.append(
                f"machine is busy: load average {load:.1f} is above {limit:g} (--allow-busy to ignore).\n"
                f"  Busiest processes right now:\n{_top_processes()}"
            )
    power = env.get("power_source")
    if not plan.allow_battery and power and "battery" in power.lower():
        problems.append("running on battery: plug in the charger (--allow-battery to ignore).")
    if not plan.allow_low_power and env.get("low_power_mode"):
        problems.append("Low Power Mode is on: turn it off in System Settings > Battery "
                        "(--allow-low-power to ignore).")
    if problems:
        raise BusyMachineError(
            "the machine isn't in a fair state to measure:\n- " + "\n- ".join(problems)
        )


def _gpu_utilization(samples: int = 3, gap_s: float = 0.5) -> list[float] | None:
    """GPU utilization % (first GPU), a few readings apart, so one brief spike doesn't refuse."""
    readings = []
    for i in range(samples):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            readings.append(float(out.splitlines()[0]))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
        if i < samples - 1:
            time.sleep(gap_s)
    return readings


def _gpu_processes() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return "\n".join("  " + line for line in out.splitlines()) or "  (none visible)"
    except (OSError, subprocess.SubprocessError):
        return "  (could not list GPU programs)"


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
    store,
    plan: Plan,
    target: _Target,
    point: float,
    repeat: int,
    ids: tuple[int, int],
    extra_env: dict | None = None,
    log=print,
    tag: str | None = None,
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
    # GPU temperature and clock around every run (D60): when A and B take turns on one
    # card, this shows whether one side ran hotter (e.g. heat left over from the other).
    gpu_start = _gpu_temp_clock()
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
    gpu_end = _gpu_temp_clock()
    if gpu_start and gpu_end:
        env["gpu_start"] = {"temp_c": gpu_start[0], "clock_mhz": gpu_start[1]}
        env["gpu_end"] = {"temp_c": gpu_end[0], "clock_mhz": gpu_end[1]}
    metrics = summarize(
        phase.results, phase.wall_s, plan.slo_ttft_ms, plan.slo_tpot_ms,
        requested_tokens=plan.output_tokens,
    )
    if metrics.get("output_len_ok_frac", 1.0) < 1.0:
        log(f"WARNING: only {metrics['output_len_ok_frac']:.0%} of requests produced "
            f"{plan.output_tokens} tokens; the server may be ignoring ignore_eos")
    run_id = store.save_run(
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
        f"run {run_id}  {target.subject}  {tag or f'repeat {repeat + 1}/{plan.repeats}'}  {plan.mode}={point:g}  "
        f"ok {metrics['n_ok']:.0f}/{metrics['n_requests']:.0f}  "
        f"ttft p50 {metrics.get('ttft_p50_ms', float('nan')):.1f} ms  "
        f"tpot p50 {metrics.get('tpot_p50_ms', float('nan')):.2f} ms  "
        f"{metrics.get('output_tok_s', float('nan')):.0f} tok/s"
    )
    if plan.cooldown_s:
        await asyncio.sleep(plan.cooldown_s)
    return run_id, metrics


async def _soak(session, store, plan: Plan, target: _Target, machine_id: int, log=print) -> dict:
    """Throwaway runs until the machine stops changing (see steady.py).

    Runs at the plan's heaviest load point, since that heats the machine most.
    Soak runs are stored under their own experiment, "<experiment>:soak", so they
    never mix into the results but the warm-up curve is kept for later study.
    Returns a summary that gets attached to every measured run's env.

    Why a minimum time: in study 4 the rule alone said "steady" after 2.2 minutes,
    before the chip had started to slow down at all; the slide then ran for another
    15 minutes during measuring. "Not changing yet" looks the same as "done changing".
    The steady check only starts counting once soak_min_s has passed. The real fix
    is to watch the heat itself (temperature and clock speed), planned for the GPU,
    where nvidia-smi reports both without admin rights.

    On a GPU machine that is what happens (D51): after each soak run we read the
    temperature and clock, and stop once the temperature rose less than 1°C over the
    last soak_gpu_window_s seconds with the clock steady (steady.gpu_settled).
    soak_min_s does not apply there: a cold GPU's temperature is visibly rising, so
    it can't be mistaken for settled the way throughput was on the Mac.
    """
    from perfhound.steady import block_change_pct, gpu_settled, is_steady

    if not plan.soak:
        return {"soak": False}
    ids = (machine_id, store.experiment(f"{plan.experiment}:soak", "soak"))
    point = max(plan.load_points)
    values: list[float] = []
    gpu: list[tuple[float, float, float]] = []  # (seconds since start, °C, MHz)
    start = time.monotonic()
    first = _gpu_temp_clock()
    rule = "gpu_temperature" if first else "throughput"
    if first:
        gpu.append((0.0, *first))
    steady = False
    while time.monotonic() - start < plan.soak_max_s:
        _, metrics = await _run_once(session, store, plan, target, point, len(values), ids,
                                     extra_env={"soak": True}, log=log, tag=f"soak {len(values) + 1}")
        values.append(metrics.get("output_tok_s", float("nan")))
        if rule == "gpu_temperature":
            reading = _gpu_temp_clock()
            if reading:
                gpu.append((time.monotonic() - start, *reading))
            if gpu_settled(gpu, window_s=plan.soak_gpu_window_s):
                steady = True
                break
        elif time.monotonic() - start >= plan.soak_min_s and is_steady(values, tolerance_pct=plan.soak_tolerance_pct):
            steady = True
            break
    elapsed = time.monotonic() - start
    summary = {"soak": True, "soak_rule": rule, "soak_steady": steady, "soak_runs": len(values),
               "soak_s": round(elapsed, 1)}
    if rule == "gpu_temperature":
        summary["soak_gpu"] = [[round(t, 1), temp, clock] for t, temp, clock in gpu]  # the warm-up curve
        detail = f"GPU {gpu[0][1]:.0f}°C to {gpu[-1][1]:.0f}°C, clock {gpu[-1][2]:.0f} MHz"
    else:
        change = block_change_pct(values)
        summary["soak_last_change_pct"] = change
        detail = f"last 3 vs 3 before {change:+.1f}%" if change is not None else "too few runs to compare"
    if steady:
        log(f"steady after {len(values)} soak runs ({elapsed / 60:.1f} min): {detail}. Measuring now.")
    else:
        log(f"WARNING: not steady after {elapsed / 60:.1f} min ({len(values)} soak runs, {detail}). "
            f"Measuring anyway; results may still include warm-up drift.")
    return summary


def _gpu_temp_clock() -> tuple[float, float] | None:
    """(temperature °C, SM clock MHz) of the first GPU, or None without an NVIDIA GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        temp, clock = (float(x) for x in out.splitlines()[0].split(","))
        return temp, clock
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


@contextlib.contextmanager
def _default_store(store):
    """The store to save into: the one given, or else Postgres (opened and closed here)."""
    if store is not None:
        yield store
        return
    with db.connect() as conn:
        yield PostgresStore(conn)


async def execute(plan: Plan, log=print, store=None) -> list[int]:
    ensure_quiet(plan, machine_info())
    run_ids: list[int] = []
    async with make_session() as session:
        target = await _target(session, plan.base_url, plan, plan.subject)
        with _default_store(store) as store:
            ids = (store.machine(machine_info()), store.experiment(plan.experiment, plan.kind))
            soak_env = await _soak(session, store, plan, target, ids[0], log)
            order_rng = random.Random(plan.seed)
            for repeat in range(plan.repeats):
                points = list(plan.load_points)
                order_rng.shuffle(points)
                for point in points:
                    run_id, _ = await _run_once(session, store, plan, target, point, repeat, ids,
                                                extra_env=soak_env, log=log)
                    run_ids.append(run_id)
    return run_ids


async def execute_ab(
    plan: Plan,
    b_url: str | None,
    a_subject: str | None = None,
    b_subject: str | None = None,
    log=print,
    after_round=None,
    store=None,
    switch=None,
) -> dict[float, dict[str, list[dict]]]:
    """Measure two servers, A (plan.base_url) and B (b_url), taking turns.

    Or, with switch instead of b_url, two servers that can't run at once (two vLLM
    versions on one GPU, D60): see _execute_ab_turns.

    Each round, at each load point, a coin flip decides whether A or B goes first.
    If the machine drifts (heats up, a background job starts), neither side
    consistently gets the earlier, cooler slot, so drift can't pose as a difference
    between A and B. Rounds = plan.repeats.

    after_round(out) is called after each round; if it returns True, we stop early.
    That's how "run until clear" plugs in (see adaptive.py).

    Returns {load point: {"A": [metrics per run], "B": [...]}} for comparing.
    """
    if (b_url is None) == (switch is None):
        raise ValueError("give b_url (two servers running at once) or switch (taking turns), not both")
    ensure_quiet(plan, machine_info())
    if switch is not None:
        subjects = {"A": a_subject, "B": b_subject}
        if a_subject is not None and a_subject == b_subject:
            # A/A: the same version on both sides. Label them apart.
            subjects = {arm: f"{a_subject} [{arm}]" for arm in subjects}
        return await _execute_turns(plan, ["A", "B"], subjects, switch, log, after_round, store, "ab")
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
        with _default_store(store) as store:
            ids = (store.machine(machine_info()), store.experiment(plan.experiment, "ab"))
            # Soak against A only: the heat belongs to the machine, not to one server.
            soak_env = await _soak(session, store, plan, targets["A"], ids[0], log)
            coin = random.Random(plan.seed)
            for repeat in range(plan.repeats):
                points = list(plan.load_points)
                coin.shuffle(points)
                for point in points:
                    order = ["A", "B"] if coin.random() < 0.5 else ["B", "A"]
                    for position, arm in enumerate(order):
                        _, metrics = await _run_once(
                            session, store, plan, targets[arm], point, repeat, ids,
                            extra_env=soak_env | {"ab_arm": arm, "ab_went_first": position == 0}, log=log,
                        )
                        out[point][arm].append(metrics)
                if after_round is not None and after_round(out):
                    break
    return out


async def execute_sweep(plan: Plan, arms: list[str], switch, subjects: dict[str, str] | None = None,
                        log=print, after_round=None, store=None) -> dict[float, dict[str, list[dict]]]:
    """Many versions taking turns on one card (Week 4, D62).

    The same as A/B taking turns, with more arms: each pass loads every arm once, in a
    freshly shuffled order, so no version always gets the same slot (first after the
    warm-up, last, right after a particular neighbour). plan.repeats = passes.
    subjects maps arm to the name stored with its runs (default: the arm itself).
    """
    if len(set(arms)) != len(arms) or len(arms) < 2:
        raise ValueError("a sweep needs at least two different arms")
    ensure_quiet(plan, machine_info())
    subjects = {arm: (subjects or {}).get(arm, arm) for arm in arms}
    return await _execute_turns(plan, list(arms), subjects, switch, log, after_round, store, "sweep")


async def _execute_turns(plan: Plan, arms: list[str], subjects: dict[str, str], switch, log, after_round,
                         store, kind: str):
    """Arms that can't run at once (two vLLM versions on one GPU, D60) take turns.

    switch(arm) stops whatever server is running, starts that arm, and returns
    its URL once it's ready. It blocks (loading a model takes about a minute), so it
    runs in a thread. It may instead return (url, startup) where startup is
    {"ready_s": seconds from start to ready, "metrics": {...}, "facts": {...},
    "log": name of the saved server log}, as vllm_log.parse_startup and the Modal side
    provide.

    Every server start is also saved as a run of its own, workload "startup" (D61), so
    startup time is compared with the same statistics as serving speed.

    Each round the order is randomised (a coin flip for two arms, a shuffle for more),
    then each arm in turn: switch to it, run every load point (shuffled), and on to
    the next. The switch happens before EVERY block, even when the same arm ends one
    round and starts the next: that way every block starts from the same state (fresh
    load, same short cool-down), whatever the order.

    Each run records arm, round, position in the round and reload time. For A/B the
    same facts are also stored under the older names ab_arm, ab_round, ab_went_first
    and ab_reload_s, which earlier studies and analyses use.
    """
    out: dict[float, dict[str, list[dict]]] = {p: {arm: [] for arm in arms} for p in plan.load_points}

    def turn_env(arm, repeat, position, reload_s=None) -> dict:
        env = {"arm": arm, "round": repeat, "position": position}
        if reload_s is not None:
            env["reload_s"] = round(reload_s, 1)
        if kind == "ab":
            env |= {"ab_arm": arm, "ab_round": repeat}
            if position is not None:
                env["ab_went_first"] = position == 0
            if reload_s is not None:
                env["ab_reload_s"] = round(reload_s, 1)
        return env

    with _default_store(store) as store:
        ids = (store.machine(machine_info()), store.experiment(plan.experiment, kind))
        starts = {arm: 0 for arm in arms}

        async def start(arm: str, session, repeat: int | None, position: int | None):
            """Switch to arm, save the start as a "startup" run, return (target, seconds)."""
            started = datetime.now(timezone.utc)
            t0 = time.monotonic()
            result = await asyncio.to_thread(switch, arm)
            switch_s = time.monotonic() - t0
            url, startup = result if isinstance(result, tuple) else (result, {})
            target = await _target(session, url, plan, subjects[arm])
            starts[arm] += 1
            # The first start of each version is "cold": nothing it caches on disk
            # exists yet. Later starts reuse it.
            _save_start(store, ids, target, startup, switch_s, started, repeat,
                        turn_env(arm, repeat, position) | {"start_for_arm": starts[arm]})
            return target, switch_s

        soak_env: dict = {}
        if plan.soak:
            # Warm the card up once, at the start. The heat belongs to the card, not a version.
            async with make_session() as session:
                target, _ = await start(arms[0], session, None, None)
                soak_env = await _soak(session, store, plan, target, ids[0], log)
        coin = random.Random(plan.seed)
        for repeat in range(plan.repeats):
            order = list(arms)
            if len(order) == 2:
                order = order if coin.random() < 0.5 else order[::-1]  # same draws as before D62
            else:
                coin.shuffle(order)
            for position, arm in enumerate(order):
                # A fresh session per block: pooled connections to the stopped server are dead.
                async with make_session() as session:
                    target, reload_s = await start(arm, session, repeat, position)
                    points = list(plan.load_points)
                    coin.shuffle(points)
                    for point in points:
                        _, metrics = await _run_once(
                            session, store, plan, target, point, repeat, ids,
                            extra_env=soak_env | turn_env(arm, repeat, position, reload_s),
                            log=log,
                        )
                        out[point][arm].append(metrics)
            if after_round is not None and after_round(out):
                break
    return out


def _save_start(store, ids, target: _Target, startup: dict, switch_s: float, started: datetime,
                repeat: int | None, env: dict) -> None:
    """Save one server start as a run of its own, workload "startup" (D61)."""
    metrics = {"switch_s": switch_s} | startup.get("metrics", {})
    if "ready_s" in startup:
        metrics["ready_s"] = startup["ready_s"]
    store.save_run(
        db.RunRecord(
            experiment_id=ids[1], machine_id=ids[0], workload="startup", subject=target.subject,
            config={"kind": "server_start", "model": target.model},
            env=volatile_env() | {"server": target.info} | env | {"server_log": startup.get("log")}
                | startup.get("facts", {}),
            repeat_idx=repeat if repeat is not None else -1,
            started_at=started, finished_at=datetime.now(timezone.utc), wall_s=switch_s,
        ),
        [], metrics,
    )


def execute_bisect(plan: Plan, commits: list[str], switch, metric: str = "tpot_mean_ms",
                   end_runs: int = 3, confirm_load: float | None = 4.0, confirm_runs: int = 3,
                   log=print, store=None):
    """Find the commit where `metric` changed, all on this one card (D67 to D72).

    commits are oldest first: commits[0] is known old-style, commits[-1] new-style.
    switch(commit) stops whatever server runs, installs and starts that commit, and
    returns (url, startup) like the sweep's switch, or None when the commit has no
    package. Each commit gets ONE server start, then runs back to back at the plan's
    single load point until the labeller is sure (D71).

    Order: warm the card up on the old end, measure both ends (end_runs each), check
    they are clearly different, then search. Once found, the culprit and the commit
    before it get confirm_runs runs at confirm_load users (D70), for `perfhound
    compare`. A plain function, not async: the search asks one question at a time, and
    each measurement runs its own short event loop. (Tests run it in a thread.)
    """
    from perfhound.bisect import SKIP, UNCLEAR, bisect, check_ends, label_until_clear

    if len(plan.load_points) != 1:
        raise ValueError("a bisect judges at one load point; pass a single --load value")
    point = plan.load_points[0]
    ensure_quiet(plan, machine_info())
    failed_starts = 0
    runs_done = 0

    with _default_store(store) as store:
        ids = (store.machine(machine_info()), store.experiment(plan.experiment, "bisect"))
        soak_env: dict = {}

        def start(commit: str, role: str) -> str | None:
            """Switch to commit; save the start; the URL, or None if it can't be tested."""
            nonlocal failed_starts
            started = datetime.now(timezone.utc)
            t0 = time.monotonic()
            try:
                result = switch(commit)
            except RuntimeError as e:  # a commit whose server won't start is untestable...
                if role != "step":
                    raise  # ...but the two ends must work
                failed_starts += 1
                log(f"  {commit[:9]}: server did not start, skipping it ({str(e).splitlines()[0]})")
                if failed_starts >= 3:  # three in a row is the setup, not the commits
                    raise
                return None
            if result is None:
                if role != "step":
                    raise ValueError(f"end commit {commit} has no package")
                log(f"  {commit[:9]}: no package, skipping it")
                return None
            failed_starts = 0
            url, startup = result

            async def save():
                async with make_session() as session:
                    target = await _target(session, url, plan, f"vllm@{commit[:9]}")
                    _save_start(store, ids, target, startup, time.monotonic() - t0, started, None,
                                {"bisect_commit": commit, "bisect_role": role})
            asyncio.run(save())
            return url

        def measure(commit: str, url: str, role: str, at: float = point) -> float:
            async def one():
                nonlocal runs_done
                async with make_session() as session:
                    target = await _target(session, url, plan, f"vllm@{commit[:9]}")
                    runs_done += 1
                    _, metrics = await _run_once(
                        session, store, plan, target, at, runs_done, ids,
                        extra_env=soak_env | {"bisect_commit": commit, "bisect_role": role, "bisect_metric": metric},
                        log=log)
                    return metrics[metric]
            return asyncio.run(one())

        # 1. Warm up on the old end, then measure both ends on this card (D69).
        url = start(commits[0], "old_end")
        if plan.soak:
            async def soak():
                async with make_session() as session:
                    target = await _target(session, url, plan, f"vllm@{commits[0][:9]}")
                    return await _soak(session, store, plan, target, ids[0], log)
            soak_env = asyncio.run(soak())
        old_end = [measure(commits[0], url, "old_end") for _ in range(end_runs)]
        url = start(commits[-1], "new_end")
        new_end = [measure(commits[-1], url, "new_end") for _ in range(end_runs)]
        log(f"ends: old {sum(old_end) / len(old_end):.3f}, new {sum(new_end) / len(new_end):.3f} ({metric})")
        check_ends(old_end, new_end)

        # 2. The search (D67): each step is one start, then runs until the label is clear.
        def label(commit: str) -> str:
            url = start(commit, "step")
            if url is None:
                return SKIP
            log(f"step: {commit[:9]}")
            result = label_until_clear(lambda: measure(commit, url, "step"), old_end, new_end, log=log)
            return SKIP if result.label == UNCLEAR else result.label

        result = bisect(commits, label)
        log(f"culprit: {', '.join(c[:9] for c in result.culprits)} after {len(result.tested)} tests")

        # 3. Confirm at another load: the culprit and the commit before it (D70).
        if confirm_load is not None and result.found:
            before = commits[commits.index(result.found) - 1]
            for commit, role in ((before, "confirm_before"), (result.found, "confirm_culprit")):
                url = start(commit, role)
                if url is not None:
                    for _ in range(confirm_runs):
                        measure(commit, url, role, at=confirm_load)
        result.ends = {"old": old_end, "new": new_end}
    return result


def plan_dict(plan: Plan) -> dict:
    return asdict(plan)
