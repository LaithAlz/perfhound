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

Bumps (D107): one cut cannot see a short stretch that goes up and comes back down (0.20.0
in the coarse sweep: 219, 252, 218 ms), because either side of any cut mixes the bump
with normal values. So the history search can also try every stretch against everything
outside it: circular binary segmentation (Olshen, Venkatraman, Lucito and Wigler,
Biostatistics 2004, built to find short raised stretches in DNA copy-number data).
It runs as a second pass, only on a segment where single cuts found nothing, and only
over stretches with both edges inside. Run first, it cost power: luck gets about 200
stretches to try per shuffle instead of about 19 cuts, so its best score rises, and the
0.14.0 regression's p went from 0.0025 to 0.017 (the look-elsewhere effect). As a second
pass, every step keeps the p-value it had, and each bump test is one more test counted
in the correction. The game trim keeps single cuts: a loading screen is a step.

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


def _stretches(n: int, min_segment: int) -> tuple[np.ndarray, np.ndarray]:
    """Every bump x[i:j] that can be tested against the rest: both edges inside, and the
    stretch and both pieces outside it have at least min_segment values. (A stretch that
    reaches an end is a single cut, already tested by the first pass.)"""
    i, j = np.triu_indices(n + 1, k=min_segment)
    ok = (i >= min_segment) & (n - j >= min_segment)
    return i[ok], j[ok]


def _stretch_scores(rows: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """t-score of each stretch against everything outside it, for each row (m rows x pairs)."""
    n = rows.shape[1]
    zeros = np.zeros((rows.shape[0], 1))
    csum = np.concatenate((zeros, np.cumsum(rows, axis=1)), axis=1)
    csq = np.concatenate((zeros, np.cumsum(rows * rows, axis=1)), axis=1)
    n_in = j - i
    n_out = n - n_in
    sum_in, sq_in = csum[:, j] - csum[:, i], csq[:, j] - csq[:, i]
    sum_out, sq_out = csum[:, [n]] - sum_in, csq[:, [n]] - sq_in
    mean_in, mean_out = sum_in / n_in, sum_out / n_out
    within = (sq_in - n_in * mean_in**2) + (sq_out - n_out * mean_out**2)
    se = np.sqrt(np.maximum(within, 0.0) / (n - 2) * (1 / n_in + 1 / n_out))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(mean_in - mean_out) / se
    return np.nan_to_num(t, nan=0.0, posinf=1e12)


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
    return (best,), p_value


def _best_stretch(x: np.ndarray, rng: np.random.Generator, min_segment: int, shuffles: int):
    """Like _best_split, but over every bump: returns its two edges and the p-value."""
    i, j = _stretches(len(x), min_segment)
    if i.size == 0:
        return None
    scores = _stretch_scores(x[None, :], i, j)[0]
    best = int(scores.argmax())
    if scores[best] == 0:
        return None
    batch = max(1, min(BATCH, 4_000_000 // i.size))  # bound memory: rows x stretches
    lucky = 0
    for done in range(0, shuffles, batch):
        rows = rng.permuted(np.tile(x, (min(batch, shuffles - done), 1)), axis=1)
        lucky += int((_stretch_scores(rows, i, j).max(axis=1) >= scores[best]).sum())
    p_value = (lucky + 1) / (shuffles + 1)
    return (int(i[best]), int(j[best])), p_value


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
    stretches: bool = False,
) -> list[ChangePoint]:
    """All change points in a history, in order. values = one number per version."""
    return search(values, min_segment, alpha, shuffles, seed, stretches).points


def search(
    values,
    min_segment: int = MIN_SEGMENT,
    alpha: float = ALPHA,
    shuffles: int = SHUFFLES,
    seed: int = 0,
    stretches: bool = False,
) -> Search:
    """find_change_points, plus the p-value of every test it ran. Each segment checked is
    one more chance for luck, so a fair correction counts the tests that found nothing too.
    stretches=True adds a second pass for bumps where single cuts found nothing (D107)."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    found: list[int] = []
    p_values: dict[int, float] = {}
    tested: list[float] = []

    segments = [(0, len(x))]
    while segments:
        start, end = segments.pop()
        cuts = None
        for test in (_best_split, _best_stretch) if stretches else (_best_split,):
            result = test(x[start:end], rng, min_segment, shuffles)
            if result is None:
                continue
            tested.append(result[1])
            if result[1] < alpha:
                cuts, p = result
                break
        if cuts is None:
            continue
        # A bump gives two change points (up, then back down) from one test.
        cps = [start + c for c in cuts]
        for cp in cps:
            found.append(cp)
            p_values[cp] = p
        bounds = [start, *cps, end]
        segments += list(zip(bounds, bounds[1:]))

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
