"""Find where gameplay starts, so loading and warm-up are left out of the numbers (D81).

Method: the change-point detector from W3, on the capture's frame times.
  1. Group frames into blocks of BLOCK frames and take each block's median. The median
     ignores a single stutter inside a block, and blocks make the detector fast on
     captures of 100,000 frames.
  2. Find change points in the block medians: places where the typical frame time
     jumps to a new level and stays there. They split the capture into stretches.
  3. Walk the stretches from the start. Gameplay starts at the first stretch that is
     steady: it lasts at least STEADY_MIN_S seconds, its block medians wobble by under
     STEADY_WOBBLE (standard deviation over average), and its second half is within
     STEADY_DRIFT of its first half. A loading screen is too jumpy. A slice of a
     warm-up is a piece of a slope, so its halves differ (the same lesson as
     steady.py: one block can't see a slow trend, comparing two blocks can).

Later stretches are never cut: a move to a heavier scene mid-capture is gameplay too.
If no stretch is steady, nothing is cut and the result says so.

A warm-up is a slope, not a jump, so the detector cuts it into a few slices. In a slow
game (33 ms frames) one slice can last over 3 seconds and wobble little; without the
drift check, the cut landed 200 frames early, at the start of the warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perfhound.changepoint import find_change_points

BLOCK = 10  # frames per block
STEADY_MIN_S = 3.0
STEADY_WOBBLE = 0.05
STEADY_DRIFT = 0.02


@dataclass(frozen=True)
class Trim:
    start: int  # first gameplay frame; 0 when nothing is cut
    settled: bool  # False: no steady stretch found, so nothing was cut
    cut_s: float  # seconds cut off the start
    stretches: tuple[tuple[int, int], ...]  # (first frame, end frame) of each stretch found


def find_gameplay_start(frame_ms, block: int = BLOCK, seed: int = 0) -> Trim:
    ms = np.asarray(frame_ms, dtype=float)
    n_blocks = ms.size // block
    if n_blocks < 6:  # too short to split; the detector needs 3 blocks a side
        return Trim(0, False, 0.0, ((0, ms.size),))
    medians = np.median(ms[: n_blocks * block].reshape(n_blocks, block), axis=1)

    cuts = [cp.index for cp in find_change_points(medians, seed=seed)]
    bounds = [0, *cuts, n_blocks]
    stretches = tuple((a * block, b * block if b < n_blocks else ms.size) for a, b in zip(bounds, bounds[1:]))

    for (a, b), (first, end) in zip(zip(bounds, bounds[1:]), stretches):
        level = medians[a:b]
        seconds = ms[first:end].sum() / 1000
        if seconds >= STEADY_MIN_S and _wobble(level) < STEADY_WOBBLE and _drift(level) < STEADY_DRIFT:
            return Trim(first, True, float(ms[:first].sum() / 1000), stretches)
    return Trim(0, False, 0.0, stretches)


def _wobble(level: np.ndarray) -> float:
    return float(level.std() / level.mean())


def _drift(level: np.ndarray) -> float:
    half = len(level) // 2
    first, second = np.median(level[:half]), np.median(level[half:])
    return float(abs(second - first) / first)
