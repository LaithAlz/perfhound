"""Game frame times into the numbers game performance is judged by (Week 6).

Input: how long each frame took, in milliseconds, in the order they were drawn.
Output: summary metrics for the long metrics table (D20), so A/Bs, sweeps,
run-until-clear and bisects work on games with no new statistics code.

Three traps this file avoids:

  * Average fps is frames divided by total time, NOT the average of each frame's fps.
    Frames 10 ms and 30 ms: 2 frames in 40 ms is 50 fps; averaging 100 fps and 33 fps
    gives 67 fps, which overstates it because fast frames are counted as often as slow
    ones even though they take less of the time.
  * "1% low" means two different things in different tools (D76), so both are stored,
    named exactly:
      low1_pct_fps  from the 99th percentile frame time: the time 99% of frames beat.
      low1_avg_fps  from the average of the slowest 1% of frames.
    Likewise low01_* for 0.1%. Both are turned into fps as 1000 / milliseconds, the
    same frames-over-time rule as the average.
  * Few frames make the worst 1% meaningless: 100 frames have one "worst 1%" frame.
    MIN_FRAMES_FOR[...] says how many frames each low needs before it is reported.

Stutter (D77): a frame more than STUTTER_RATIO times the median of the STUTTER_WINDOW
frames before it, so it means "a sudden jump against what came just before" at any
frame rate. The median, not the average, so one stutter doesn't raise the bar for the
next. The first STUTTER_WINDOW frames have nothing before them and are not judged.
"""

from __future__ import annotations

import math

import numpy as np

# At least 10 frames inside the slowest slice, or the "low" is one or two frames' luck.
MIN_FRAMES_FOR = {"low1": 1_000, "low01": 10_000}
STUTTER_WINDOW = 20
STUTTER_RATIO = 2.0


def stutters(frame_ms, window: int = STUTTER_WINDOW, ratio: float = STUTTER_RATIO) -> np.ndarray:
    """Positions of the frames that are stutters (D77)."""
    ms = np.asarray(frame_ms, dtype=float)
    if ms.size <= window:
        return np.array([], dtype=int)
    before = np.lib.stride_tricks.sliding_window_view(ms[:-1], window)  # row j = the window before frame j + window
    judged = ms[window:]
    return np.flatnonzero(judged > ratio * np.median(before, axis=1)) + window


def frame_metrics(frame_ms) -> dict[str, float]:
    """Summary metrics of one capture. Lows are left out when there are too few frames."""
    ms = np.asarray(frame_ms, dtype=float)
    if ms.size < 2:
        raise ValueError("need at least 2 frames")
    if (ms <= 0).any() or not np.isfinite(ms).all():
        raise ValueError("frame times must be positive, finite milliseconds")

    out = {
        "frames": float(ms.size),
        "duration_s": float(ms.sum() / 1000),
        "avg_fps": float(ms.size / ms.sum() * 1000),  # frames over time, not mean of per-frame fps
        "frametime_mean_ms": float(ms.mean()),
        "frametime_p50_ms": float(np.percentile(ms, 50)),
        "frametime_p99_ms": float(np.percentile(ms, 99)),
        "frametime_max_ms": float(ms.max()),
    }
    hitches = stutters(ms)
    out["stutter_count"] = float(hitches.size)
    out["stutters_per_min"] = float(hitches.size / (ms.sum() / 60_000))
    out["stutter_time_pct"] = float(ms[hitches].sum() / ms.sum() * 100)  # share of the time spent in them
    for name, share in (("low1", 0.01), ("low01", 0.001)):
        if ms.size < MIN_FRAMES_FOR[name]:
            continue
        out[f"{name}_pct_fps"] = 1000 / float(np.percentile(ms, 100 * (1 - share)))
        worst = np.sort(ms)[-math.ceil(ms.size * share):]  # the slowest share of frames, at least one
        out[f"{name}_avg_fps"] = 1000 / float(worst.mean())
    return out


def capture_metrics(frame_ms, display_ms=None) -> dict[str, float]:
    """frame_metrics on the frames made, plus what the screen showed when known (D79).

    The shown-frame numbers get a display_ prefix: display_avg_fps, display_low1_pct_fps...
    display_ms is lined up with frame_ms, NaN for a frame never shown; dropped_pct is
    the share of frames made but never shown.
    """
    out = frame_metrics(frame_ms)
    display_ms = None if display_ms is None else np.asarray(display_ms, dtype=float)
    if display_ms is not None and np.isfinite(display_ms).sum() >= 2:
        never_shown = np.isnan(display_ms)
        shown = frame_metrics(display_ms[~never_shown])
        for name in ("avg_fps", "low1_pct_fps", "low1_avg_fps", "low01_pct_fps", "low01_avg_fps"):
            if name in shown:
                out[f"display_{name}"] = shown[name]
        out["dropped_pct"] = float(never_shown.mean() * 100)
    return out
