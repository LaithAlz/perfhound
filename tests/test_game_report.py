"""Comparing game setups (D82): one capture is one measurement."""

from datetime import datetime, timezone

import numpy as np

from perfhound.compare import compare, verdict
from perfhound.framegen import Loading, Scene, WarmUp, generate
from perfhound.frames import capture_metrics
from perfhound.report import Run, format_game, game_report
from perfhound.trim import find_gameplay_start

NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)


def captures(ms_per_capture, seed0, game="Cyberpunk", **settings):
    """One capture per entry: loading, warm-up, then gameplay at that frame time."""
    runs = []
    for i, ms in enumerate(ms_per_capture):
        cap = generate([Loading(100), WarmUp(100, 2 * ms, ms), Scene(3_000, ms)], seed=seed0 + i)
        trim = find_gameplay_start(cap.frame_ms)
        runs.append(Run(id=seed0 + i, workload="game", subject=game, load=None,
                        env={"trim_settled": trim.settled}, metrics=capture_metrics(cap.frame_ms[trim.start:]),
                        gpu="RTX 4070", started_at=NOW, config={"tool": "presentmon2", **settings}))
    return runs


def test_a_slower_driver_is_caught_and_a_repeat_is_not():
    # Each capture runs a little differently (the PC is never identical): about +/-1%.
    old = captures([10.0, 10.1, 9.9, 10.05, 9.95], 0, driver="566")
    new = captures([10.5, 10.6, 10.4, 10.55, 10.45], 100, driver="571")  # 5% slower frames
    again = captures([10.02, 9.92, 10.08, 9.98, 10.0], 200, driver="566", run="2")

    rep = game_report(old + new + again)
    assert rep.setups == ["Cyberpunk driver=566", "Cyberpunk driver=571", "Cyberpunk driver=566 run=2"]
    by_setup = {s: dict(results) for s, results in rep.versus_first}

    fps = by_setup["Cyberpunk driver=571"]["avg_fps"]
    assert verdict("avg_fps", fps) == "REAL: worse" and -6 < fps.change_pct < -4
    assert verdict("avg_fps", by_setup["Cyberpunk driver=566 run=2"]["avg_fps"]).startswith("can't tell")
    assert "REAL: worse" in format_game(rep)


def test_pooling_frames_would_call_one_unlucky_capture_real():
    # Same setup twice (an A/A). Captures differ by about 1% (warm PC, background task):
    # per capture, that's correctly "can't tell". Pooled as 15,000 frames a side, the same
    # 1% looks like a sure thing. This is why the capture is the unit (D82).
    rng = np.random.default_rng(0)
    a_ms = [10.0 * (1 + rng.normal(0, 0.01)) for _ in range(5)]
    b_ms = [10.0 * (1 + rng.normal(0, 0.01)) for _ in range(5)]
    a, b = captures(a_ms, 0), captures(b_ms, 100)

    per_capture = compare([r.metrics["frametime_mean_ms"] for r in a], [r.metrics["frametime_mean_ms"] for r in b])
    assert not per_capture.clear

    def frames(ms_list, seed0):
        return np.concatenate([generate([Scene(3_000, ms)], seed=seed0 + i).frame_ms for i, ms in enumerate(ms_list)])

    pooled = compare(frames(a_ms, 0), frames(b_ms, 100))
    assert pooled.clear  # the trap: "REAL" from the very same setup


def test_one_capture_a_side_says_so():
    rep = game_report(captures([10.0], 0, driver="566") + captures([10.5], 100, driver="571"))
    assert rep.versus_first[0][1] == []
    assert "needs at least 2 captures on each side" in format_game(rep)
