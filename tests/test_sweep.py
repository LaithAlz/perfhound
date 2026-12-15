"""Many versions taking turns on one card (D62): three fake servers, one secretly slower."""

import asyncio

import pytest
from aiohttp import web

from perfhound.bench import Plan, execute_sweep
from perfhound.compare import compare_runs, verdict

PASSES = 4
ARMS = ["v1", "v2", "v3"]  # v3 is 15% slower


async def _start(app):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


def _sweep(experiment="sweep-test"):
    from perfhound.mockserver import build_app

    calls = []

    async def go():
        servers = {arm: await _start(build_app(*ms, jitter_pct=10))
                   for arm, ms in zip(ARMS, [(20, 4), (20, 4), (23, 4.6)])}

        def switch(arm):
            calls.append(arm)
            return servers[arm][1]

        try:
            plan = Plan(base_url="unused", experiment=experiment, load_points=(1, 4), repeats=PASSES,
                        requests=16, warmup=2, output_tokens=16, seed=5,
                        allow_busy=True, allow_battery=True, allow_low_power=True)
            return await execute_sweep(plan, ARMS, switch, {a: f"fake@{a}" for a in ARMS}, log=lambda *_: None)
        finally:
            for runner, _ in servers.values():
                await runner.cleanup()

    return asyncio.run(go()), calls


def test_each_pass_loads_every_version_once_in_a_fresh_order(conn):
    out, calls = _sweep()
    passes = [calls[i:i + len(ARMS)] for i in range(0, len(calls), len(ARMS))]
    assert len(passes) == PASSES and all(sorted(p) == ARMS for p in passes)
    assert len({tuple(p) for p in passes}) > 1  # shuffled, not a fixed rotation
    for point in (1.0, 4.0):
        assert all(len(out[point][arm]) == PASSES for arm in ARMS)


def test_sweep_finds_the_slower_version(conn):
    out, _ = _sweep("sweep-test-slow")
    c = dict(compare_runs(out[4.0]["v1"], out[4.0]["v3"]))["tpot_p50_ms"]
    assert verdict("tpot_p50_ms", c) == "REAL: worse", c


def test_sweep_runs_are_labelled_by_version_and_turn(conn):
    _sweep("sweep-test-env")
    rows = conn.execute(
        "SELECT r.workload, r.subject, r.env FROM runs r JOIN experiments e ON e.id = r.experiment_id "
        "WHERE e.name = 'sweep-test-env' AND e.kind = 'sweep'").fetchall()
    inference = [(s, env) for w, s, env in rows if w == "inference"]
    startup = [env for w, _, env in rows if w == "startup"]
    assert len(inference) == PASSES * len(ARMS) * 2 and len(startup) == PASSES * len(ARMS)
    assert {s for s, _ in inference} == {f"fake@{a}" for a in ARMS}
    assert all({"arm", "round", "position", "reload_s"} <= env.keys() for _, env in inference)
    assert not any("ab_arm" in env for _, env in inference)  # A/B's older names are for A/B only


def test_a_sweep_needs_at_least_two_different_versions():
    plan = Plan(base_url="x", experiment="x", allow_busy=True, allow_battery=True, allow_low_power=True)
    for arms in (["v1"], ["v1", "v1"]):
        with pytest.raises(ValueError, match="two different"):
            asyncio.run(execute_sweep(plan, arms, lambda arm: "x"))
