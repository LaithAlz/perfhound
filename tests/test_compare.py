import numpy as np
import pytest

from perfhound.compare import Comparison, Selector, compare, verdict

OLD_STOVE = [14.1, 13.8, 14.5, 14.0, 14.3]
NEW_STOVE = [13.2, 13.5, 12.9, 13.4, 13.1]


def test_clearly_separated_groups_are_a_real_change():
    c = compare(OLD_STOVE, NEW_STOVE)
    assert c.change_pct == pytest.approx(-6.5, abs=0.1)
    assert c.high_pct < 0  # the whole range is on the "lower" side
    assert c.clear
    assert c.runs_needed is None


def test_identical_groups_are_not_a_real_change():
    rng = np.random.default_rng(1)
    same = rng.normal(100, 5, size=40)
    c = compare(same[:20], same[20:])
    assert c.low_pct < 0 < c.high_pct  # range crosses zero
    assert not c.clear


def test_unclear_small_change_suggests_more_runs():
    a = [100, 104, 97, 102, 99]
    b = [101, 105, 99, 103, 101]  # about 1.4% higher, wobble about 2.7%
    c = compare(a, b)
    assert not c.clear
    assert c.runs_needed is not None and c.runs_needed > 5


def test_more_runs_narrow_the_range():
    rng = np.random.default_rng(2)
    few = compare(rng.normal(100, 5, 5), rng.normal(103, 5, 5))
    many = compare(rng.normal(100, 5, 80), rng.normal(103, 5, 80))
    assert (many.high_pct - many.low_pct) < (few.high_pct - few.low_pct) / 2


def test_verdict_knows_which_direction_is_good():
    up = Comparison(5, 5, 100, 110, 10, 5, 15, True, None)
    assert verdict("output_tok_s", up) == "REAL: better"  # more throughput is good
    assert verdict("ttft_p50_ms", up) == "REAL: worse"  # more latency is bad


def test_needs_two_runs_per_side():
    with pytest.raises(ValueError):
        compare([1.0], [1.0, 2.0])


def test_selector_parsing():
    assert Selector.parse("aa-mac-v1") == Selector("aa-mac-v1")
    assert Selector.parse("aa-mac-v1@4") == Selector("aa-mac-v1", 4.0)
    assert Selector.parse("aa-mac-v1@1[:8]") == Selector("aa-mac-v1", 1.0, None, 8)
    assert Selector.parse("x@0.5[8:]") == Selector("x", 0.5, 8, None)
    with pytest.raises(ValueError):
        Selector.parse("bad[[")
