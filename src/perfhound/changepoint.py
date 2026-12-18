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
# 9,999 shuffles: the smallest p-value a shuffle test can report is 1/(shuffles + 1), so
# 999 could never show anything rarer than 1 in 1,000. The strongest changes then all
# tie at 0.001, which hides how strong they are and starves the many-tests correction
# below (D104). The shuffles run as one batch, so this costs well under a second more.
SHUFFLES = 9999
BATCH = 2000  # shuffles scored at once; bounds memory on long series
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


def _max_scores(rows: np.ndarray, min_segment: int) -> np.ndarray:
    """The best split score of each row: split_scores for many shuffled series at once."""
    m, n = rows.shape
    k = np.arange(min_segment, n - min_segment + 1)
    zeros = np.zeros((m, 1))
    csum = np.concatenate((zeros, np.cumsum(rows, axis=1)), axis=1)
    csq = np.concatenate((zeros, np.cumsum(rows * rows, axis=1)), axis=1)
    n_left, n_right = k, n - k
    sum_left, sum_right = csum[:, k], csum[:, [n]] - csum[:, k]
    sq_left, sq_right = csq[:, k], csq[:, [n]] - csq[:, k]
    mean_left, mean_right = sum_left / n_left, sum_right / n_right
    within = (sq_left - n_left * mean_left**2) + (sq_right - n_right * mean_right**2)
    se = np.sqrt(np.maximum(within, 0.0) / (n - 2) * (1 / n_left + 1 / n_right))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(mean_left - mean_right) / se
    return np.nan_to_num(t, nan=0.0, posinf=1e12).max(axis=1)


def _best_split(x: np.ndarray, rng: np.random.Generator, min_segment: int, shuffles: int):
    scores = split_scores(x, min_segment)
    best = int(scores.argmax())
    if scores[best] == 0:
        return None
    lucky = 0
    for done in range(0, shuffles, BATCH):
        rows = rng.permuted(np.tile(x, (min(BATCH, shuffles - done), 1)), axis=1)
        lucky += int((_max_scores(rows, min_segment) >= scores[best]).sum())
    p_value = (lucky + 1) / (shuffles + 1)
    return best, p_value


@dataclass
class Search:
    points: list[ChangePoint]  # the change points found, in order
    tested: list[float]  # the p-value of every split tested, found or not (for D104)


def find_change_points(
    values,
    min_segment: int = MIN_SEGMENT,
    alpha: float = ALPHA,
    shuffles: int = SHUFFLES,
    seed: int = 0,
) -> list[ChangePoint]:
    """All change points in a history, in order. values = one number per version."""
    return search(values, min_segment, alpha, shuffles, seed).points


def search(
    values,
    min_segment: int = MIN_SEGMENT,
    alpha: float = ALPHA,
    shuffles: int = SHUFFLES,
    seed: int = 0,
) -> Search:
    """find_change_points, plus the p-value of every test it ran. Each segment checked is
    one more chance for luck, so a fair correction counts the tests that found nothing too."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    found: list[int] = []
    p_values: dict[int, float] = {}
    tested: list[float] = []

    segments = [(0, len(x))]
    while segments:
        start, end = segments.pop()
        result = _best_split(x[start:end], rng, min_segment, shuffles)
        if result is None:
            continue
        split, p = result
        tested.append(p)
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
    return Search(out, tested)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """q-values for a family of tests (Benjamini and Hochberg, 1995), in the input's order.

    Testing many series means luck will eventually pass one. The fix used here: sort the
    p-values, give the k-th smallest of m the bar 5% x k/m, and report each test's q-value,
    the smallest false-alarm share at which it would still pass. Reporting every finding
    with q under 0.05 means that, on average, under 5% of what is reported is a fluke.
    The family must include the tests that found nothing: leaving them out shrinks m and
    makes every bar look easier than it is.
    """
    m = len(p_values)
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=float)[order] * m / np.arange(1, m + 1)
    # A q-value can't exceed the one ranked above it: take the running minimum from the top.
    q_sorted = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    q = np.empty(m)
    q[order] = q_sorted
    return q.tolist()
