"""Is the machine done warming up?

A laptop measured cold runs fast, heats up, slows itself down, then settles
(study 3: about 180 tok/s falling to about 115 over 10 minutes, then flat).
Measuring during that slide mixes "the machine is warming up" into every number.
So before measuring, we do throwaway runs until the numbers stop moving.

The rule: compare the average of the last `window` runs to the average of the
`window` runs before them. Steady when they differ by less than `tolerance_pct`.

Why not "the last 3 runs agree with each other"? Replayed on study 3, the first
three runs (180, 184, 177) agree within 4% while the slide hasn't started yet.
A single block of runs can't see a slow trend; comparing two blocks can.
Replayed on study 3, this rule calls it steady at run 14, right after the slide.

Known limit: a very slow slide (under about 1.5% per run) looks steady to it.
"""

from __future__ import annotations

from statistics import fmean


def block_change_pct(values: list[float], window: int = 3) -> float | None:
    """% change from the previous block of `window` runs to the latest block."""
    if len(values) < 2 * window:
        return None
    before = fmean(values[-2 * window : -window])
    after = fmean(values[-window:])
    return (after - before) / before * 100


def is_steady(values: list[float], window: int = 3, tolerance_pct: float = 5.0) -> bool:
    change = block_change_pct(values, window)
    return change is not None and abs(change) < tolerance_pct
