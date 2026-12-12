"""Warm up until steady: the rule, replayed on real data, and wired end to end."""

import asyncio
import random

from perfhound.steady import block_change_pct, is_steady

# Study 3 (aa-mac-v3), 1 user, throughput of identical runs in time order.
STUDY3 = [180, 184, 177, 168, 143, 137, 141, 126, 124, 113,
          105, 115, 118, 119, 124, 123, 117, 125, 123, 116]


def _first_steady(values):
    return next((i for i in range(1, len(values) + 1) if is_steady(values[:i])), None)


def test_study3_is_steady_right_after_the_slide():
    # Not during the slide, and not at the start (180, 184, 177 agree, but the slide is coming).
    assert _first_steady(STUDY3) == 14


def test_needs_two_blocks_before_deciding():
    assert block_change_pct([100] * 5) is None
    assert not is_steady([100] * 5)
    assert is_steady([100] * 6)


def test_flat_but_noisy_is_steady_soon():
    rng = random.Random(1)
    flat = [120 * (1 + rng.gauss(0, 0.05)) for _ in range(30)]  # 5% wobble, like study 3's flat part
    first = _first_steady(flat)
    assert first is not None and first <= 12


def test_a_real_slide_is_never_steady():
    sliding = [180 * 0.97**i for i in range(30)]  # 3% slower every run
    assert _first_steady(sliding) is None


def test_soak_runs_first_and_is_kept_apart(conn):
    from aiohttp import web

    from perfhound.bench import Plan, execute
    from perfhound.mockserver import build_app

    async def go():
        runner = web.AppRunner(build_app(5, 1))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            plan = Plan(base_url=url, experiment="soak-test", load_points=(1, 2), repeats=2,
                        requests=8, warmup=1, output_tokens=8, soak=True, soak_min_s=1.0,
                        allow_busy=True, allow_battery=True, allow_low_power=True)
            return await execute(plan, log=lambda *_: None)
        finally:
            await runner.cleanup()

    measured = asyncio.run(go())
    rows = conn.execute(
        """SELECT e.name, r.env->>'soak', r.env->>'soak_steady', r.config->>'concurrency',
                  (r.env->>'soak_s')::float
           FROM runs r JOIN experiments e ON e.id = r.experiment_id ORDER BY r.started_at"""
    ).fetchall()
    soak = [r for r in rows if r[0] == "soak-test:soak"]
    real = [r for r in rows if r[0] == "soak-test"]
    assert len(real) == len(measured) == 4
    assert len(soak) >= 6  # needs two blocks of 3 to decide
    assert all(float(r[3]) == 2 for r in soak)  # soaks at the heaviest load point
    assert all(r[1] == "true" and r[2] == "true" for r in real)  # each measured run says it was soaked
    assert rows[: len(soak)] == soak  # all soaking happens before any measuring
    # The fake server is steady from the first run; the soak still lasts the minimum time,
    # because "not changing yet" can't be told apart from "done changing" (study 4).
    assert all(r[4] >= 1.0 for r in real)


# --- GPU: watch the temperature (D51) ---

from perfhound.steady import gpu_settled

# Smoke test 1 on the A10, roughly: (seconds, °C, MHz)
SMOKE_GPU = [(0, 37.8, 1695), (15, 46.3, 1695), (30, 47.8, 1695), (60, 52.4, 1695)]


def test_gpu_still_heating_is_not_settled():
    assert not gpu_settled(SMOKE_GPU)  # +14.6°C over the last minute


def test_gpu_flat_for_a_minute_is_settled():
    flat = SMOKE_GPU + [(90, 61.0, 1695), (120, 61.4, 1695), (150, 61.6, 1680)]
    assert gpu_settled(flat)  # +0.6°C since t=90, clock within 1%


def test_gpu_needs_a_full_minute_of_readings():
    assert not gpu_settled([(0, 60.0, 1695), (30, 60.0, 1695)])


def test_gpu_clock_dropping_is_not_settled():
    # Temperature flat, but the chip is slowing itself down: that's throttling, not settled.
    assert not gpu_settled([(0, 80.0, 1695), (60, 80.2, 1500)])


def test_gpu_soak_waits_for_the_temperature(conn, monkeypatch):
    from aiohttp import web

    from perfhound import bench
    from perfhound.bench import Plan, execute
    from perfhound.mockserver import build_app

    # A fake GPU that heats with time, like a real one: 40°C at the start, +50°C per
    # second, holding at 70°C from 0.6 s on. (Time, not readings: every run also reads
    # the temperature, so a reading-based fake would heat faster the more it's read.)
    import time
    t0 = time.monotonic()
    monkeypatch.setattr(bench, "_gpu_temp_clock",
                        lambda: (min(70.0, 40.0 + 50.0 * (time.monotonic() - t0)), 1695.0))
    monkeypatch.setattr(bench, "ensure_quiet", lambda *a, **k: None)

    async def go():
        runner = web.AppRunner(build_app(5, 1))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            plan = Plan(base_url=url, experiment="gpu-soak-test", load_points=(1,), repeats=1,
                        requests=8, warmup=1, output_tokens=8, soak=True, soak_gpu_window_s=0.2)
            return await execute(plan, log=lambda *_: None)
        finally:
            await runner.cleanup()

    asyncio.run(go())
    env = conn.execute(
        "SELECT r.env FROM runs r JOIN experiments e ON e.id = r.experiment_id WHERE e.name = 'gpu-soak-test'"
    ).fetchone()[0]
    assert env["soak_rule"] == "gpu_temperature" and env["soak_steady"]
    assert env["soak_s"] >= 0.6  # never stopped while it was still heating
    curve = env["soak_gpu"]
    assert curve[0][1] < 45 and curve[-1][1] == 70  # the warm-up curve is kept with every run
