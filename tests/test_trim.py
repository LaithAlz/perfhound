import numpy as np
import pytest

from perfhound.framegen import Loading, Scene, Stutter, WarmUp, generate
from perfhound.trim import find_gameplay_start

SEEDS = range(10)


@pytest.mark.parametrize(
    "timeline",
    [
        [Loading(300), WarmUp(200, 20.0, 10.0), Scene(5_000, 10.0)],  # the usual story
        [Loading(300), WarmUp(1_000, 25.0, 10.0), Scene(5_000, 10.0)],  # long warm-up
        [Loading(300), WarmUp(200, 8.0, 4.0), Scene(10_000, 4.0)],  # fast game, 250 fps
        [Loading(300), WarmUp(200, 50.0, 33.3), Scene(2_000, 33.3)],  # slow game, 30 fps
    ],
    ids=["story", "long-warm-up", "fast-game", "slow-game"],
)
def test_lands_within_three_blocks_of_the_true_start(timeline):
    for seed in SEEDS:
        cap = generate(timeline, seed=seed)
        trim = find_gameplay_start(cap.frame_ms)
        assert trim.settled
        assert abs(trim.start - cap.gameplay_start) <= 30, (seed, trim.start, cap.gameplay_start)


def test_loading_alone_without_warm_up_is_cut_exactly():
    cap = generate([Loading(300), Scene(5_000, 10.0)], seed=1)
    assert find_gameplay_start(cap.frame_ms).start == 300


def test_nothing_is_cut_when_it_starts_in_gameplay():
    cap = generate([Scene(5_000, 10.0)], [Stutter(1_000, 60.0)], seed=1)
    trim = find_gameplay_start(cap.frame_ms)
    assert (trim.start, trim.settled, trim.cut_s) == (0, True, 0.0)


def test_a_heavier_scene_later_is_kept():
    cap = generate([Loading(300), WarmUp(200, 20.0, 10.0), Scene(3_000, 10.0), Scene(3_000, 18.0)], seed=1)
    trim = find_gameplay_start(cap.frame_ms)
    assert abs(trim.start - 500) <= 30
    assert any(first > 3_000 for first, _ in trim.stretches)  # the scene change was seen, and not cut


def test_never_settles_cuts_nothing_and_says_so():
    cap = generate([Loading(2_000)], seed=1)  # all loading screen
    trim = find_gameplay_start(cap.frame_ms)
    assert (trim.start, trim.settled) == (0, False)


def test_cut_seconds_add_up():
    cap = generate([Loading(300), Scene(5_000, 10.0)], seed=2)
    trim = find_gameplay_start(cap.frame_ms)
    assert trim.cut_s == pytest.approx(np.sum(cap.frame_ms[: trim.start]) / 1000)
