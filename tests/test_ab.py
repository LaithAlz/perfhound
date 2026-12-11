"""End to end: two fake servers, B secretly 5% slower. Does the A/B pipeline catch it?"""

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
                requests=16, warmup=2, output_tokens=16, seed=3,
            )
            return await execute_ab(plan, b_url, log=lambda *_: None)
        finally:
            await a_runner.cleanup()
            await b_runner.cleanup()

    return asyncio.run(go())


def test_ab_catches_a_known_5pct_slowdown(conn):
    # A: 20 ms to first token, 4 ms between tokens.  B: both 5% slower.
    results = _run_ab((20, 4), (21, 4.2))
    arms = results[4.0]
    assert len(arms["A"]) == len(arms["B"]) == ROUNDS

    by_metric = dict(compare_runs(arms["A"], arms["B"]))
    for metric in ("ttft_p50_ms", "tpot_p50_ms"):
        c = by_metric[metric]
        assert verdict(metric, c) == "REAL: worse", (metric, c)
        # Measured change is a bit under 5%: the client's fixed overhead (about 1 to 3 ms)
        # is added to both sides, which dilutes the percentage.
        assert 1 < c.change_pct < 9, (metric, c.change_pct)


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
