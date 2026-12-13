"""Run until clear: stop an A/B comparison as soon as the answer is known.

The trap is peeking. Our rule ("real if the 95% range doesn't cross zero") is wrong 5%
of the time per check. Check after every round and those chances add up, so two
identical servers will eventually be called different. The standard fix, used here:

  * only look at a few fixed points (after 3, 6, 12 and 24 rounds), and
  * use a stricter bar when looking (a 99% range instead of 95%).

At each checkpoint there are three possible answers:
  REAL       the 99% range is entirely on one side of zero: stop, it changed.
  CONTINUE   not clear yet and more checkpoints remain: run more rounds.
  NO CHANGE  the last checkpoint, still not clear: stop. Any change is smaller than
             the range we report.

simulate() checks the whole rule against fake data whose answer we know, so the false
alarm rate is measured, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perfhound.compare import Comparison, compare

CHECKPOINTS = (3, 6, 12, 24)
CONFIDENCE = 0.99


@dataclass
class Decision:
    outcome: str  # "REAL", "CONTINUE" or "NO CHANGE"
    rounds: int
    comparison: Comparison


def decide(a: list[float], b: list[float], checkpoints=CHECKPOINTS, confidence=CONFIDENCE) -> Decision | None:
    """Verdict at a checkpoint, or None if this round count isn't a checkpoint."""
    rounds = min(len(a), len(b))
    if rounds not in checkpoints:
        return None
    c = compare(a, b, confidence)
    if c.clear:
        return Decision("REAL", rounds, c)
    if rounds == max(checkpoints):
        return Decision("NO CHANGE", rounds, c)
    return Decision("CONTINUE", rounds, c)


# ------------------------------------------------------------- the real runner

async def run_until_clear(
    plan, b_url: str | None, metric: str, a_subject=None, b_subject=None, checkpoints=CHECKPOINTS, log=print,
    switch=None,
) -> tuple[Decision, dict[str, list[dict]]]:
    """A/B with taking turns (bench.execute_ab), peeking only at the checkpoints.

    One main metric decides when to stop: checking several at every peek would give
    luck several chances. The others are still reported at the end, for information.
    """
    from perfhound.bench import execute_ab

    if len(plan.load_points) != 1:
        raise ValueError("run-until-clear compares at one load point; pass a single --load value")
    plan.repeats = max(checkpoints)  # the most rounds we'll ever run
    decisions: list[Decision] = []

    def after_round(out) -> bool:
        arms = next(iter(out.values()))
        a = [r[metric] for r in arms["A"] if metric in r]
        b = [r[metric] for r in arms["B"] if metric in r]
        if len(a) != len(arms["A"]) or len(b) != len(arms["B"]):
            raise ValueError(f"metric {metric!r} missing from some runs")
        d = decide(a, b, checkpoints)
        if d is None:
            return False
        c = d.comparison
        log(f"  peek at round {d.rounds}: {metric} {c.change_pct:+.1f}% "
            f"(could really be {c.low_pct:+.1f}% to {c.high_pct:+.1f}%, 99% range) -> {d.outcome}")
        decisions.append(d)
        return d.outcome != "CONTINUE"

    out = await execute_ab(plan, b_url, a_subject, b_subject, log=log, after_round=after_round, switch=switch)
    return decisions[-1], next(iter(out.values()))


# ------------------------------------------------------------------ simulation

@dataclass
class SimResult:
    rule: str
    true_change_pct: float
    called_real_pct: float  # how often the rule said REAL
    avg_rounds: float  # machine time spent, in rounds


def _run_rule(a_all: np.ndarray, b_all: np.ndarray, checkpoints, confidence) -> tuple[bool, int]:
    for n in checkpoints:
        c = compare(a_all[:n], b_all[:n], confidence)
        if c.clear:
            return True, n
    return False, checkpoints[-1]


RULES = {
    # name: (checkpoints, confidence)
    "check every round, 95% (naive)": (tuple(range(3, 25)), 0.95),
    "check at 3/6/12/24, 95%": (CHECKPOINTS, 0.95),
    "check at 3/6/12/24, 99% (ours)": (CHECKPOINTS, 0.99),
    "no peeking: 24 rounds, check once, 95%": ((24,), 0.95),
}


def simulate(true_change_pct: float, cv: float = 0.03, trials: int = 2000, seed: int = 0) -> list[SimResult]:
    """Fake A/B comparisons with a known answer, scored under each rule.

    Each run's value is drawn around 100 (A) or 100 + change (B), wobbling by `cv`.
    The same fake data is given to every rule, so they are compared fairly.
    """
    rng = np.random.default_rng(seed)
    max_n = 24
    a = rng.normal(100.0, 100.0 * cv, size=(trials, max_n))
    b = rng.normal(100.0 + true_change_pct, 100.0 * cv, size=(trials, max_n))
    out = []
    for name, (checkpoints, confidence) in RULES.items():
        hits, rounds = 0, 0
        for i in range(trials):
            real, n = _run_rule(a[i], b[i], checkpoints, confidence)
            hits += real
            rounds += n
        out.append(SimResult(name, true_change_pct, 100.0 * hits / trials, rounds / trials))
    return out
