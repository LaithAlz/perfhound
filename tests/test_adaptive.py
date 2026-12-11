import numpy as np

from perfhound.adaptive import decide, simulate
from perfhound.compare import compare


def _sim(change):
    return {r.rule: r for r in simulate(change, trials=600, seed=7)}


def test_peeking_every_round_raises_false_alarms_and_our_rule_does_not():
    sims = _sim(0)  # A and B identical: every REAL is a false alarm
    assert sims["check every round, 95% (naive)"].called_real_pct > 12
    assert sims["check at 3/6/12/24, 99% (ours)"].called_real_pct < 5


def test_big_changes_stop_early():
    ours = _sim(10)["check at 3/6/12/24, 99% (ours)"]
    assert ours.called_real_pct > 99
    assert ours.avg_rounds < 8  # versus 24 rounds without stopping early


def test_decide_only_answers_at_checkpoints():
    a = [100, 101, 99, 100]
    assert decide(a[:4], a[:4]) is None  # 4 isn't a checkpoint


def test_decide_outcomes():
    rng = np.random.default_rng(0)
    a = rng.normal(100, 3, 24)
    assert decide(a[:3], a[:3] * 1.5).outcome == "REAL"  # obvious change, stop at 3
    same = rng.normal(100, 3, 24)
    assert decide(a[:6], same[:6]).outcome == "CONTINUE"
    assert decide(a, same).outcome == "NO CHANGE"  # last checkpoint, still unclear


def test_99_range_is_wider_than_95():
    a, b = [100, 102, 98, 101, 99], [103, 105, 101, 104, 102]
    c95, c99 = compare(a, b, 0.95), compare(a, b, 0.99)
    assert (c99.high_pct - c99.low_pct) > (c95.high_pct - c95.low_pct)
