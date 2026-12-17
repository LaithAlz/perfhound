"""Frame-time metrics, checked on small cases worked out by hand."""

import pytest

from perfhound.frames import MIN_FRAMES_FOR, frame_metrics


def test_average_fps_is_frames_over_time_not_the_average_of_each_frames_fps():
    m = frame_metrics([10.0, 30.0])  # 2 frames in 40 ms
    assert m["avg_fps"] == pytest.approx(50.0)  # not (100 + 33.3) / 2 = 66.7
    assert m["duration_s"] == pytest.approx(0.04)


def test_the_two_kinds_of_1_percent_low_on_the_d76_example():
    # Scaled up from D76's 100 frames so there are enough for a 1% low: 980 frames of
    # 10 ms, 10 of 20 ms, 10 of 50 ms (stutters). The slowest 1% is exactly the 10 stutters.
    frames = [10.0] * 980 + [20.0] * 10 + [50.0] * 10
    m = frame_metrics(frames)
    assert m["low1_avg_fps"] == pytest.approx(1000 / 50)  # 20 fps: dominated by the stutters
    assert m["low1_pct_fps"] == pytest.approx(1000 / 20, rel=0.05)  # about 49 fps: barely sees them
    assert m["frametime_p50_ms"] == 10.0 and m["frametime_max_ms"] == 50.0


def test_one_huge_stutter_moves_the_average_of_the_worst_not_the_percentile():
    smooth = [10.0] * 2000
    one_freeze = smooth[:-1] + [500.0]  # a half-second freeze
    a, b = frame_metrics(smooth), frame_metrics(one_freeze)
    assert b["low1_pct_fps"] == pytest.approx(a["low1_pct_fps"])  # percentile: unchanged
    assert b["low1_avg_fps"] < a["low1_avg_fps"] * 0.5  # average of worst 20 frames: more than halved
    assert b["avg_fps"] == pytest.approx(a["avg_fps"] * 0.976, rel=0.001)  # the average barely moves


def test_lows_are_left_out_when_there_are_too_few_frames():
    m = frame_metrics([10.0] * (MIN_FRAMES_FOR["low1"] - 1))
    assert "low1_pct_fps" not in m and "low01_pct_fps" not in m
    m = frame_metrics([10.0] * MIN_FRAMES_FOR["low1"])
    assert "low1_pct_fps" in m and "low01_pct_fps" not in m


@pytest.mark.parametrize("bad", [[10.0], [10.0, 0.0], [10.0, -1.0], [10.0, float("nan")]])
def test_rejects_impossible_frame_times(bad):
    with pytest.raises(ValueError):
        frame_metrics(bad)
