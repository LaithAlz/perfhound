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
