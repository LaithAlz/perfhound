"""Find change points: where a history of results jumps to a new level and stays there.

Method: "try every split", the approach MongoDB's performance team published
(Daly et al., "The Use of Change Point Detection to Identify Software Performance
Regressions in a Continuous Integration System", ICPE 2020, arXiv 2003.00584) and that
Apache Otava (formerly Hunter, arXiv 2301.03034) is built on. Ours is a simplified
version that compares averages; theirs uses a distance measure that also catches
changes in spread.

1. For every possible split point, compare everything before it with everything after:
   score = gap between the two averages / how much the values wobble
   (the same "gap versus wobble" idea as compare.py).
2. The split with the highest score is the best candidate.
3. Is it real or luck? Trying every split is like peeking at every position, so the
   best split always looks somewhat impressive, even in pure noise. Shuffle test:
   shuffle the history many times (destroying any real change), find the best split
   score in each shuffle, and count how often luck alone scores as high as ours.
   If rarely (under 1% of shuffles), the change point is real.
4. If real, repeat on the part before and the part after, to find more change points.

Detected change points are SUSPECTS, not verdicts. Each check is another chance for luck
to fool us (about 1 in 100 per segment checked), so over a long history the occasional
fluke is expected. Before anyone is alerted, a suspect is confirmed by rerunning the
versions on either side of it with `perfhound ab --until-clear`: taking turns on the
same machine, which also rules out drift. That's how MongoDB's team works too: change
points go to triage, not straight to alerts.

Segments shorter than MIN_SEGMENT are never split off, so one weird value that
bounces back can't become a "change point" on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_SEGMENT = 3
SHUFFLES = 999
ALPHA = 0.01  # accept a change point if luck scores this high in under 1% of shuffles


@dataclass
class ChangePoint:
    index: int  # first position of the new level
    before_mean: float
    after_mean: float
    change_pct: float
    p_value: float  # fraction of shuffles where luck scored at least as high


def split_scores(x: np.ndarray, min_segment: int = MIN_SEGMENT) -> np.ndarray:
    """Score of every split point k (left = x[:k], right = x[k:]). Invalid splits get 0.

    score = |mean(left) - mean(right)| / (pooled wobble * sqrt(1/n_left + 1/n_right))
    That is the classic two-sample t statistic, computed for all splits at once with
    running sums, so it is fast enough to repeat for hundreds of shuffles.
    """
    n = len(x)
    scores = np.zeros(n + 1)
    if n < 2 * min_segment:
        return scores
    k = np.arange(min_segment, n - min_segment + 1)
    csum = np.concatenate(([0.0], np.cumsum(x)))
    csq = np.concatenate(([0.0], np.cumsum(x * x)))
    n_left, n_right = k, n - k
    sum_left, sum_right = csum[k], csum[n] - csum[k]
    sq_left, sq_right = csq[k], csq[n] - csq[k]
    mean_left, mean_right = sum_left / n_left, sum_right / n_right
    # Squared distance from each side's own average, added up over both sides.
    within = (sq_left - n_left * mean_left**2) + (sq_right - n_right * mean_right**2)
    pooled_var = np.maximum(within, 0.0) / (n - 2)
    se = np.sqrt(pooled_var * (1 / n_left + 1 / n_right))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(mean_left - mean_right) / se
    scores[k] = np.nan_to_num(t, nan=0.0, posinf=1e12)
    return scores


def _best_split(x: np.ndarray, rng: np.random.Generator, min_segment: int, shuffles: int):
    scores = split_scores(x, min_segment)
    best = int(scores.argmax())
    if scores[best] == 0:
        return None
    lucky = 0
    for _ in range(shuffles):
        if split_scores(rng.permutation(x), min_segment).max() >= scores[best]:
            lucky += 1
    p_value = (lucky + 1) / (shuffles + 1)
    return best, p_value


def find_change_points(
    values,
    min_segment: int = MIN_SEGMENT,
    alpha: float = ALPHA,
    shuffles: int = SHUFFLES,
    seed: int = 0,
) -> list[ChangePoint]:
    """All change points in a history, in order. values = one number per version."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    found: list[int] = []
    p_values: dict[int, float] = {}

    segments = [(0, len(x))]
    while segments:
        start, end = segments.pop()
        result = _best_split(x[start:end], rng, min_segment, shuffles)
        if result is None:
            continue
        split, p = result
        if p >= alpha:
            continue
        cp = start + split
        found.append(cp)
        p_values[cp] = p
        segments += [(start, cp), (cp, end)]

    # Describe each change by the levels between its neighbouring change points.
    found.sort()
    bounds = [0, *found, len(x)]
    out = []
    for i, cp in enumerate(found, start=1):
        before = float(x[bounds[i - 1]:cp].mean())
        after = float(x[cp:bounds[i + 1]].mean())
        out.append(ChangePoint(cp, before, after, (after - before) / before * 100, p_values[cp]))
    return out
