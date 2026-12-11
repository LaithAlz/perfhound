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


# On a GPU we can watch the heat itself (decision D51): nvidia-smi reports the
# temperature and clock speed. A GPU has warmed up when its temperature has stopped
# climbing. Unlike throughput, a cold GPU's temperature is plainly rising from the
# first run, so "not changing yet" can't be mistaken for "done changing".
# (Smoke test: 38 to 52°C in about a minute, clock steady at 1695 MHz.)


def gpu_settled(
    readings: list[tuple[float, float, float]],
    window_s: float = 60.0,
    max_rise_c: float = 1.0,
    max_clock_change_pct: float = 2.0,
) -> bool:
    """readings: (seconds, temperature °C, clock MHz), oldest first.

    Settled when, compared with the last reading at least `window_s` ago, the
    temperature rose less than `max_rise_c` and the clock moved less than
    `max_clock_change_pct`. Needs at least `window_s` of readings to decide.
    """
    if not readings:
        return False
    now_t, now_temp, now_clock = readings[-1]
    past = [r for r in readings if now_t - r[0] >= window_s]
    if not past:
        return False
    _, then_temp, then_clock = past[-1]
    clock_change = abs(now_clock - then_clock) / then_clock * 100 if then_clock else 0.0
    return now_temp - then_temp < max_rise_c and clock_change < max_clock_change_pct
