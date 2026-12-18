"""Bisect: find the one commit where a measurement changed, like "guess my number".

We know the first commit in the list is old-style and the last is new-style. Somewhere
in between, one commit changed things. Test the commit in the middle: if it is already
new-style the change is at or before it, otherwise the change is after it. Each test
halves what is left, so 666 commits take about 10 tests.

This file is only the search. It does not measure anything: it asks a `label` function
about one commit at a time, and that function answers "old", "new" or "skip" (the
commit cannot be tested, e.g. no prebuilt package exists for it). That keeps the search
testable in a fraction of a second, with no GPU.

A skipped commit is worked around by testing its nearest neighbour instead. If the only
commits left are skipped ones, the answer is a short list instead of one commit, the
same as `git bisect` reports ("the first bad commit could be any of ...").

The labeller (bottom of the file) turns measurements into "old" or "new" (D71): it
labels a commit only when its range is clearly on one side of the halfway line between
the two ends, measures more when not, and says "unclear" after 12 runs. The search
treats "unclear" like "skip": a commit we could not judge is handled like one we could
not test.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

OLD, NEW, SKIP = "old", "new", "skip"


@dataclass
class BisectResult:
    culprits: list[str]  # one commit if found exactly; several if skips hide which one
    tested: list[tuple[str, str]] = field(default_factory=list)  # (commit, label) in order
    ends: dict[str, list[float]] = field(default_factory=dict)  # the two ends' runs, if measured

    @property
    def found(self) -> str | None:
        return self.culprits[0] if len(self.culprits) == 1 else None


def bisect(commits: list[str], label: Callable[[str], str]) -> BisectResult:
    """commits are oldest first; commits[0] is known old-style, commits[-1] known new-style.

    The ends are not labelled here: they are measured as the reference points the
    label function compares against (D69).
    """
    if len(commits) < 2:
        raise ValueError("a bisect needs a known old-style and a known new-style commit")

    last_old = 0                  # index of the newest commit known to be old-style
    first_new = len(commits) - 1  # index of the oldest commit known to be new-style
    skipped: set[int] = set()
    tested: list[tuple[str, str]] = []

    while first_new - last_old > 1:
        pick = _pick(last_old, first_new, skipped)
        if pick is None:  # everything between the two is untestable
            break
        answer = label(commits[pick])
        if answer not in (OLD, NEW, SKIP):
            raise ValueError(f"label must return 'old', 'new' or 'skip', got {answer!r}")
        tested.append((commits[pick], answer))
        if answer == NEW:
            first_new = pick
        elif answer == OLD:
            last_old = pick
        else:
            skipped.add(pick)

    # The change is in the first new-style commit, or hidden in a skipped one before it.
    return BisectResult(culprits=commits[last_old + 1 : first_new + 1], tested=tested)


def _pick(last_old: int, first_new: int, skipped: set[int]) -> int | None:
    """The middle commit between the two, or its nearest testable neighbour."""
    middle = (last_old + first_new + 1) // 2
    for distance in range(first_new - last_old):
        for i in (middle - distance, middle + distance):
            if last_old < i < first_new and i not in skipped:
                return i
    return None


# ------------------------------------------------------------------ the labeller

LABEL_CHECKPOINTS = (3, 6, 12)
LABEL_CONFIDENCE = 0.99
UNCLEAR = "unclear"


@dataclass
class Label:
    label: str  # "old", "new" or "unclear"
    runs: list[float]
    line: float  # the halfway line between the two ends
    low: float  # range the commit's true value could be in, minus the line
    high: float


def check_ends(old_end: list[float], new_end: list[float]) -> None:
    """The two ends must be clearly different on this card, or there is nothing to find."""
    from perfhound.compare import compare

    c = compare(old_end, new_end, LABEL_CONFIDENCE)
    if not c.clear:
        raise ValueError(
            f"the two ends are not clearly different on this card ({c.change_pct:+.2f}%, could be "
            f"{c.low_pct:+.2f}% to {c.high_pct:+.2f}%): a bisect would only follow noise"
        )


def classify(runs: list[float], old_end: list[float], new_end: list[float],
             confidence: float = LABEL_CONFIDENCE) -> Label:
    """Which end do these runs look like? "unclear" if the range crosses the halfway line.

    The line is the midpoint of the two ends' averages. The gap between the commit's
    average and the line is uncertain for three reasons: the commit's own wobble, and
    the wobble of each end's average (each counts a quarter, because the line is half
    of each). The range widens that by a t multiplier, as in compare.py.
    """
    from perfhound.noise import t_multiplier

    c, o, n = (np.asarray(x, dtype=float) for x in (runs, old_end, new_end))
    if min(len(c), len(o), len(n)) < 2:
        raise ValueError("need at least 2 runs of the commit and of each end")
    line = (o.mean() + n.mean()) / 2
    gap = c.mean() - line
    parts = [c.var(ddof=1) / len(c), o.var(ddof=1) / len(o) / 4, n.var(ddof=1) / len(n) / 4]
    sizes = [len(c), len(o), len(n)]
    uncertainty = math.sqrt(sum(parts))
    # Welch-Satterthwaite: how many runs' worth of evidence the uncertainty rests on.
    df = sum(parts) ** 2 / sum(p**2 / (k - 1) for p, k in zip(parts, sizes)) if sum(parts) else sum(sizes) - 3
    margin = t_multiplier(max(1, math.floor(df)), confidence) * uncertainty
    low, high = gap - margin, gap + margin

    old_side = 1 if o.mean() > line else -1  # which side of the line the old end is on
    if low > 0 or high < 0:
        on_old_side = (low > 0) == (old_side > 0)
        label = OLD if on_old_side else NEW
    else:
        label = UNCLEAR
    return Label(label, [float(x) for x in c], float(line), float(low), float(high))


def label_until_clear(measure_once: Callable[[], float], old_end: list[float], new_end: list[float],
                      checkpoints=LABEL_CHECKPOINTS, log=print) -> Label:
    """Measure one commit until it is clearly old or new, peeking only at the checkpoints."""
    runs: list[float] = []
    while True:
        runs.append(measure_once())
        if len(runs) in checkpoints:
            result = classify(runs, old_end, new_end)
            log(f"    after {len(runs)} runs: average {np.mean(runs):.3f}, line {result.line:.3f}, "
                f"gap could be {result.low:+.3f} to {result.high:+.3f} -> {result.label}")
            if result.label != UNCLEAR or len(runs) == max(checkpoints):
                return result


# ------------------------------------------------------------- per-commit packages

WHEELS = "https://wheels.vllm.ai"


def wheel_url(index_html: str, commit: str) -> str | None:
    """The Linux x86 vLLM package for one commit, from its page on wheels.vllm.ai (D68).

    The page lists packages as links like
    ../../<commit>/vllm-0.14.0rc1.dev168%2Bgc2ff33cc8-cp38-abi3-manylinux_2_31_x86_64.whl
    Some commits list two (a release-candidate name and a dev name for the same build);
    either is that commit, so take the first. None when the commit has no package.
    """
    import re

    found = re.findall(r'href="\.\./\.\./([0-9a-f]{40})/(vllm-[^"]+x86_64\.whl)"', index_html)
    for sha, name in found:
        if sha == commit:
            return f"{WHEELS}/{sha}/{name}"
    return None


def commits_between(good: str, bad: str) -> list[str]:
    """[good, every commit after it on the way to bad, oldest first], from GitHub (via gh).

    The list a bisect searches (D98 keeps it, so the dashboard can place each tested
    commit). Asking GitHub again for the same range gives the same list in the same order.
    """
    import json
    import subprocess

    out = subprocess.run(["gh", "api", "--paginate", f"repos/vllm-project/vllm/compare/{good}...{bad}?per_page=100",
                          "-q", ".commits[].sha"], capture_output=True, text=True, check=True).stdout.split()
    full_good = json.loads(subprocess.run(["gh", "api", f"repos/vllm-project/vllm/commits/{good}"],
                                          capture_output=True, text=True, check=True).stdout)["sha"]
    if not out or not out[-1].startswith(bad):
        raise ValueError(f"GitHub's list doesn't end at {bad}; is it after {good} on the same line?")
    return [full_good, *out]


def narrowing(commits: list[str], tested: list[tuple[str, str]]) -> list[dict]:
    """The window of suspects after each test, replayed from the labels (D98).

    Starts as the whole range: commits[0] is old-style, commits[-1] new-style. An "old"
    answer moves the left edge up to that commit, a "new" one the right edge down; a skip
    leaves both. The culprit is the first new-style commit, so after each test it lies in
    (left, right]: right - left commits are still suspects.
    """
    where = {c: i for i, c in enumerate(commits)}
    left, right = 0, len(commits) - 1
    out = []
    for commit, label in tested:
        i = where[commit]
        if label == OLD:
            left = max(left, i)
        elif label == NEW:
            right = min(right, i)
        out.append({"commit": commit, "position": i, "label": label, "left": left, "right": right,
                    "suspects": right - left})
    return out
