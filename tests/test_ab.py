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
    # Near 15% is expected, a bit under when quiet: the client's fixed overhead (about 0.3 ms
    # per token, 1 to 3 ms per first token) is added to both sides and dilutes it. The upper
    # bound has room because the full suite runs other heavy tests at the same time: a few
    # ms of laptop delay on a 23 ms request is several percent, and once measured 18.8%.
    # The bounds still catch a broken pipeline (0%, or a doubled 30%).
    for metric in ("ttft_p50_ms", "tpot_p50_ms"):
        assert 8 < by_metric[metric].change_pct < 25, (metric, by_metric[metric].change_pct)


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


# ---------------------------------------------------------------- taking turns (D60)

def _run_turns(a_ms, b_ms, a_subject=None, b_subject=None, rounds=ROUNDS, experiment="ab-turns-test"):
    """A/B in taking-turns mode. Both fake servers run, but switch() decides which one
    is "loaded", and records every call so the tests can check when switching happened."""
    from perfhound.mockserver import build_app

    calls = []

    async def go():
        a_runner, a_url = await _start(build_app(*a_ms, jitter_pct=10))
        b_runner, b_url = await _start(build_app(*b_ms, jitter_pct=10))
        urls = {"A": a_url, "B": b_url}

        def switch(arm):
            calls.append(arm)
            return urls[arm]

        try:
            plan = Plan(
                base_url=a_url, experiment=experiment, load_points=(1, 4), repeats=rounds,
                requests=16, warmup=2, output_tokens=16, seed=3, allow_busy=True, allow_battery=True, allow_low_power=True,
            )
            return await execute_ab(plan, None, a_subject, b_subject, log=lambda *_: None, switch=switch)
        finally:
            await a_runner.cleanup()
            await b_runner.cleanup()

    return asyncio.run(go()), calls


def test_turns_catch_a_known_slowdown(conn):
    results, _ = _run_turns((20, 4), (23, 4.6))
    for point in (1.0, 4.0):
        arms = results[point]
        assert len(arms["A"]) == len(arms["B"]) == ROUNDS
        c = dict(compare_runs(arms["A"], arms["B"]))["tpot_p50_ms"]
        assert verdict("tpot_p50_ms", c) == "REAL: worse", (point, c)


def test_turns_reload_before_every_block_even_the_same_arm_twice(conn):
    _, calls = _run_turns((20, 4), (20, 4))
    assert len(calls) == 2 * ROUNDS  # one switch per block, never skipped
    rounds = [calls[i:i + 2] for i in range(0, len(calls), 2)]
    assert all(sorted(r) == ["A", "B"] for r in rounds)  # each round runs both, once
    # With seed 3 the coin does put the same arm at the end of one round and the start
    # of the next at least once, so the "always reload" case really is exercised.
    assert any(rounds[i][1] == rounds[i + 1][0] for i in range(len(rounds) - 1))
    # Coin-flipped, not alternating by rule.
    assert len({tuple(r) for r in rounds}) == 2


def test_turns_record_round_and_reload_time(conn):
    _run_turns((20, 4), (20, 4), rounds=2, experiment="ab-turns-env")
    envs = [r[0] for r in conn.execute(
        "SELECT r.env FROM runs r JOIN experiments e ON e.id = r.experiment_id "
        "WHERE e.name = 'ab-turns-env' AND r.workload = 'inference' ORDER BY r.started_at").fetchall()]
    assert len(envs) == 2 * 2 * 2  # rounds x arms x load points
    assert {e["ab_round"] for e in envs} == {0, 1}
    assert all("ab_reload_s" in e and e["ab_arm"] in ("A", "B") for e in envs)


def test_every_server_start_is_saved_as_a_startup_run(conn):
    _run_turns((20, 4), (20, 4), rounds=2, experiment="ab-turns-startup")
    rows = conn.execute(
        "SELECT r.env, (SELECT jsonb_object_agg(m.name, m.value) FROM run_metrics m WHERE m.run_id = r.id) "
        "FROM runs r JOIN experiments e ON e.id = r.experiment_id "
        "WHERE e.name = 'ab-turns-startup' AND r.workload = 'startup' ORDER BY r.started_at").fetchall()
    assert len(rows) == 2 * 2  # one per block: rounds x arms
    assert all("switch_s" in metrics for _, metrics in rows)
    assert sorted(env["start_for_arm"] for env, _ in rows) == [1, 1, 2, 2]  # first start of each arm is marked
    # Speed comparisons ignore them: a server start has no tokens per second.
    from perfhound.compare import Selector, load_runs
    assert len(load_runs(conn, Selector.parse("ab-turns-startup"))) == 2 * 2 * 2


def test_turns_same_version_on_both_sides_is_labelled_apart(conn):
    _run_turns((20, 4), (20, 4), "vllm@0.35.0", "vllm@0.35.0", rounds=1, experiment="ab-turns-aa")
    subjects = {r[0] for r in conn.execute(
        "SELECT r.subject FROM runs r JOIN experiments e ON e.id = r.experiment_id WHERE e.name = 'ab-turns-aa'")}
    assert subjects == {"vllm@0.35.0 [A]", "vllm@0.35.0 [B]"}


def test_ab_needs_exactly_one_of_b_url_or_switch():
    import pytest

    plan = Plan(base_url="http://x", experiment="x", allow_busy=True, allow_battery=True, allow_low_power=True)
    for b_url, switch in ((None, None), ("http://y", lambda arm: "http://y")):
        with pytest.raises(ValueError, match="b_url"):
            asyncio.run(execute_ab(plan, b_url, switch=switch))
