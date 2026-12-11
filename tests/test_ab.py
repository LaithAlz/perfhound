"""End to end: two fake servers, B secretly slower. Does the A/B pipeline catch it?"""

import asyncio

from aiohttp import web

from perfhound.bench import Plan, execute_ab
from perfhound.compare import compare_runs, verdict

ROUNDS = 6


async def _start(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def _run_ab(a_ms: tuple[float, float], b_ms: tuple[float, float]):
    from perfhound.mockserver import build_app

    async def go():
        a_runner, a_url = await _start(build_app(*a_ms, jitter_pct=10))
        b_runner, b_url = await _start(build_app(*b_ms, jitter_pct=10))
        try:
            plan = Plan(
                base_url=a_url, experiment="ab-test", load_points=(4,), repeats=ROUNDS,
                requests=16, warmup=2, output_tokens=16, seed=3, allow_busy=True, allow_battery=True, allow_low_power=True,
            )
            return await execute_ab(plan, b_url, log=lambda *_: None)
        finally:
            await a_runner.cleanup()
            await b_runner.cleanup()

    return asyncio.run(go())


def test_ab_catches_a_known_slowdown(conn):
    # A: 20 ms to first token, 4 ms between tokens.  B: both 15% slower.
    # Why 15% and not 5%: a test must pass every time. On a busy laptop, 6 rounds
    # catches 5% only most of the time (that's what adaptive repeats is for).
    # 15% is caught every time, so a failure here means the pipeline is broken.
    results = _run_ab((20, 4), (23, 4.6))
    arms = results[4.0]
    assert len(arms["A"]) == len(arms["B"]) == ROUNDS

    by_metric = dict(compare_runs(arms["A"], arms["B"]))
    for metric in ("ttft_p50_ms", "tpot_p50_ms", "output_tok_s"):
        c = by_metric[metric]
        assert verdict(metric, c) == "REAL: worse", (metric, c)
    # A bit under 15% is expected: the client's fixed overhead (about 0.3 ms per token,
    # 1 to 3 ms per first token) is added to both sides, which dilutes the percentage.
    for metric in ("ttft_p50_ms", "tpot_p50_ms"):
        assert 8 < by_metric[metric].change_pct < 18, (metric, by_metric[metric].change_pct)


def test_ab_order_is_coin_flipped_and_recorded(conn):
    _run_ab((5, 1), (5, 1))
    rows = conn.execute(
        """
        SELECT r.repeat_idx, r.subject, r.env->>'ab_arm', (r.env->>'ab_went_first')::bool
        FROM runs r ORDER BY r.started_at
        """
    ).fetchall()
    assert len(rows) == 2 * ROUNDS
    firsts = [arm for _, _, arm, first in rows if first]
    assert len(firsts) == ROUNDS  # exactly one side goes first each round
    assert set(firsts) == {"A", "B"}  # and it isn't always the same side
    # Both mocks report the same software, so the runner labels them apart.
    assert {subject for _, subject, _, _ in rows} == {"server@mock [A]", "server@mock [B]"}


def test_run_until_clear_stops_early_on_an_obvious_change(conn):
    from perfhound.adaptive import run_until_clear
    from perfhound.mockserver import build_app

    async def go():
        a_runner, a_url = await _start(build_app(20, 4, jitter_pct=10))
        b_runner, b_url = await _start(build_app(25, 5, jitter_pct=10))  # 25% slower
        try:
            plan = Plan(base_url=a_url, experiment="ab-until-clear", load_points=(4,),
                        requests=16, warmup=2, output_tokens=16, seed=5, allow_busy=True, allow_battery=True, allow_low_power=True)
            return await run_until_clear(plan, b_url, "output_tok_s", log=lambda *_: None)
        finally:
            await a_runner.cleanup()
            await b_runner.cleanup()

    decision, arms = asyncio.run(go())
    assert decision.outcome == "REAL"
    # Usually stops at the first peek (round 3). With only 3 runs per side and the
    # strict 99% bar, one noisy run can push it to the second peek (round 6), which
    # is correct behaviour. Either way, far fewer than 24 rounds.
    assert decision.rounds in (3, 6)
    assert len(arms["A"]) == len(arms["B"]) == decision.rounds
