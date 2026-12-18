"""Change points planted in fake histories: does the detector find them, and only them?"""

import numpy as np
import pytest

from perfhound.changepoint import find_change_points, split_scores


def _history(levels, seed=0, cv=0.03):
    """levels = [(how many versions, true value), ...], plus 3% random wobble."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(v, v * cv, n) for n, v in levels])


def test_finds_a_single_planted_drop():
    x = _history([(30, 140), (30, 126)])  # 10% slower from version 30 on
    cps = find_change_points(x)
    assert len(cps) == 1
    assert abs(cps[0].index - 30) <= 1
    assert -13 < cps[0].change_pct < -7


def test_finds_two_planted_changes():
    # Slower at 25, fixed at 50. With this seed, noise also makes a lasting-looking bump
    # at 41, which the detector flags (a fluke, about 1 in 200). That's why detected
    # change points are only suspects, confirmed by an A/B rerun before anyone is
    # alerted. So this test demands that both planted changes are found, and allows
    # an occasional extra suspect.
    x = _history([(25, 140), (25, 126), (25, 140)])
    idx = [cp.index for cp in find_change_points(x)]
    for planted in (25, 50):
        assert any(abs(i - planted) <= 1 for i in idx), (planted, idx)


def test_false_alarm_rate_on_pure_noise_is_low():
    flagged = sum(
        bool(find_change_points(_history([(60, 140)], seed=s), shuffles=199, seed=s))
        for s in range(100)
    )
    assert flagged <= 5  # designed for about 1 to 2 in 100


def test_pure_noise_has_no_change_points():
    x = _history([(60, 140)], seed=3)
    assert find_change_points(x) == []


def test_one_weird_value_is_not_a_change_point():
    x = _history([(60, 140)], seed=4)
    x[30] = 100  # one very slow run that bounces straight back
    assert find_change_points(x) == []


def test_split_scores_peak_at_the_true_split():
    x = np.array([10.0] * 10 + [20.0] * 10) + np.tile([0.1, -0.1], 10)
    assert split_scores(x).argmax() == 10


def test_benjamini_hochberg_matches_the_textbook_example():
    from perfhound.changepoint import benjamini_hochberg

    # Sorted bars m*p/k: 0.005 -> 0.02, 0.01 -> 0.02, 0.03 -> 0.04, 0.04 -> 0.04 (same as R's p.adjust).
    assert benjamini_hochberg([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    # A q-value never drops below its p-value, and never exceeds 1.
    q = benjamini_hochberg([0.2, 0.9, 0.5])
    assert all(qv >= p for qv, p in zip(q, [0.2, 0.9, 0.5])) and max(q) <= 1.0


def test_search_counts_every_test_including_the_ones_that_find_nothing():
    from perfhound.changepoint import search

    flat = search(np.random.default_rng(3).normal(100, 2, 24))
    assert flat.points == [] and len(flat.tested) == 1  # one test, nothing found: still counted
    step = search(np.r_[np.random.default_rng(4).normal(100, 2, 12), np.random.default_rng(5).normal(110, 2, 12)])
    assert len(step.points) == 1 and len(step.tested) == 3  # the whole, then each side
    assert step.points[0].p_value == pytest.approx(1 / 10_000)  # 9,999 shuffles: floor is 1 in 10,000


# Bumps (D107): a short stretch that goes up and comes back down.

def test_one_cut_misses_a_short_bump_and_stretches_find_both_edges():
    # A 15% slower version between normal ones, 5 runs each.
    x = _history([(10, 220), (5, 253), (10, 220)], seed=1, cv=0.01)
    assert find_change_points(x) == []  # the blind spot, kept as a record of why
    idx = [cp.index for cp in find_change_points(x, stretches=True)]
    assert idx == [10, 15]


def test_stretches_still_find_a_plain_step():
    x = _history([(30, 140), (30, 126)])
    cps = find_change_points(x, stretches=True)
    assert len(cps) == 1 and abs(cps[0].index - 30) <= 1


def test_stretches_keep_the_false_alarm_rate_low():
    flagged = sum(
        bool(find_change_points(_history([(60, 140)], seed=s), shuffles=199, seed=s, stretches=True))
        for s in range(100)
    )
    assert flagged <= 5  # the shuffle test scores shuffles the same way, so still about 1 in 100


def test_stretches_never_split_off_one_weird_value():
    x = _history([(60, 140)], seed=4)
    x[30] = 100
    assert find_change_points(x, stretches=True) == []
