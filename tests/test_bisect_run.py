"""Piece 4: rehearse the whole bisect with fake servers, where we choose the culprit.

Two fake servers stand in for "vLLM before the change" and "vLLM after it", 25% faster
per token (a laptop's timing noise is far bigger than a GPU's, so the fake gap is
wider). Every fake commit before the culprit is served by the old one, every commit
from the culprit on by the new one. One commit has no package and one fails to
start, like the real window's two packageless commits.
"""

import asyncio

import pytest
from aiohttp import web

from perfhound.bench import Plan, execute_bisect
from perfhound.mockserver import build_app

COMMITS = [f"{i:02d}" + "0" * 38 for i in range(40)]  # fake 40-character commit ids
CULPRIT = COMMITS[23]


async def _start(app):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


def _rehearse(experiment, culprit=CULPRIT, no_package=(), broken=(), new_itl_ms=6.0):
    calls = []

    async def go():
        old = await _start(build_app(10, 8.0, jitter_pct=10))
        new = await _start(build_app(10, new_itl_ms, jitter_pct=10))

        def switch(commit):
            calls.append(commit)
            if commit in no_package:
                return None
            if commit in broken:
                raise RuntimeError("vLLM did not start (exited with code 1)")
            url = new[1] if COMMITS.index(commit) >= COMMITS.index(culprit) else old[1]
            return url, {"ready_s": 0.1, "log": f"{commit[:9]}.log", "facts": {"commit": commit}}

        try:
            plan = Plan(base_url="unused", experiment=experiment, kind="bisect", load_points=(1,), repeats=1,
                        requests=8, warmup=1, output_tokens=24, seed=3, soak=False,
                        allow_busy=True, allow_battery=True, allow_low_power=True)
            return await asyncio.to_thread(execute_bisect, plan, COMMITS, switch, log=lambda *_: None)
        finally:
            await old[0].cleanup()
            await new[0].cleanup()

    return asyncio.run(go()), calls


def test_finds_the_culprit_we_planted_around_an_untestable_commit(conn):
    result, calls = _rehearse("bisect-test", no_package={COMMITS[20]}, broken={COMMITS[30]})
    assert result.found == CULPRIT
    assert calls[:2] == [COMMITS[0], COMMITS[-1]]  # the two ends are measured first
    assert len(result.ends["old"]) == len(result.ends["new"]) == 3
    assert len(result.tested) <= 8  # about log2(38) = 6, plus the skips


def test_saves_every_start_and_run_and_confirms_at_4_users(conn):
    result, calls = _rehearse("bisect-test-saved")
    rows = conn.execute(
        "SELECT r.workload, r.env->>'bisect_role', r.config->>'concurrency' FROM runs r "
        "JOIN experiments e ON e.id = r.experiment_id WHERE e.name = 'bisect-test-saved'").fetchall()
    roles = [role for _, role, _ in rows]
    assert roles.count("old_end") == 1 + 3 and roles.count("new_end") == 1 + 3  # a start + 3 runs each
    confirm = [(w, c) for w, role, c in rows if role == "confirm_culprit"]
    assert ("startup", None) in confirm and confirm.count(("inference", "4.0")) == 3
    assert calls[-2:] == [COMMITS[22], CULPRIT]  # the commit before the culprit, then the culprit


def test_refuses_to_search_when_the_ends_are_the_same(conn):
    with pytest.raises(ValueError, match="not clearly different"):
        _rehearse("bisect-test-same", new_itl_ms=8.0)


def test_three_broken_commits_in_a_row_stop_the_run(conn):
    # Three failures in a row point at the setup, not at vLLM: stop instead of
    # skipping everything and reporting a meaningless range.
    with pytest.raises(RuntimeError, match="did not start"):
        _rehearse("bisect-test-broken", broken=set(COMMITS[1:-1]))
