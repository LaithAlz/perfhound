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
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

OLD, NEW, SKIP = "old", "new", "skip"


@dataclass
class BisectResult:
    culprits: list[str]  # one commit if found exactly; several if skips hide which one
    tested: list[tuple[str, str]] = field(default_factory=list)  # (commit, label) in order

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
