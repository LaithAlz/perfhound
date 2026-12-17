"""Fake game captures with a known answer (D78).

A capture is written as a scripted timeline, for example

    generate([Loading(300), WarmUp(200, 20.0, 10.0), Scene(5_000, 10.0)],
             stutters=[Stutter(1_200, 45.0), Stutter(3_400, 60.0)], seed=1)

and comes back with its answer key: where each phase starts and ends and where the
stutters were planted. Tests then check that the measuring code finds exactly that.

Wobble: real frames are never identical, so each frame of a warm-up or scene is its
planned time times (1 + noise), noise drawn with standard deviation `wobble` (3%
by default, near the spread of the real Death Stranding capture). The same seed
always gives the same frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Loading:
    """A loading screen: slow, jumpy frames anywhere between low_ms and high_ms."""

    frames: int
    low_ms: float = 30.0
    high_ms: float = 200.0


@dataclass(frozen=True)
class WarmUp:
    """Frames easing in a straight line from from_ms to to_ms (shaders, caches filling)."""

    frames: int
    from_ms: float
    to_ms: float
    wobble: float = 0.03


@dataclass(frozen=True)
class Scene:
    """Steady gameplay at ms per frame (10 ms = 100 fps)."""

    frames: int
    ms: float
    wobble: float = 0.03


@dataclass(frozen=True)
class Stutter:
    """One frame that takes ms, at position `at` in the whole capture."""

    at: int
    ms: float


Phase = Loading | WarmUp | Scene


@dataclass(frozen=True)
class Span:
    """Where one phase sits in the capture: frames start .. end-1."""

    kind: str  # "loading", "warm_up" or "scene"
    start: int
    end: int


@dataclass(frozen=True)
class Capture:
    frame_ms: np.ndarray
    phases: tuple[Span, ...]  # the answer key for trimming
    stutters: tuple[int, ...]  # the answer key for stutter detection, sorted

    @property
    def gameplay_start(self) -> int:
        """First frame after all loading and warm-up at the start: what auto-trim should find."""
        for span in self.phases:
            if span.kind == "scene":
                return span.start
        return len(self.frame_ms)


_KIND = {Loading: "loading", WarmUp: "warm_up", Scene: "scene"}


def generate(timeline: list[Phase], stutters: list[Stutter] = (), seed: int = 0) -> Capture:
    if not timeline:
        raise ValueError("a capture needs at least one phase")
    rng = np.random.default_rng(seed)
    parts, spans, start = [], [], 0
    for phase in timeline:
        if phase.frames < 1:
            raise ValueError(f"{phase} has no frames")
        parts.append(_frames(phase, rng))
        spans.append(Span(_KIND[type(phase)], start, start + phase.frames))
        start += phase.frames

    ms = np.concatenate(parts)
    for s in stutters:
        if not 0 <= s.at < ms.size:
            raise ValueError(f"stutter at frame {s.at} is outside the {ms.size}-frame capture")
        ms[s.at] = s.ms
    return Capture(ms, tuple(spans), tuple(sorted(s.at for s in stutters)))


def _frames(phase: Phase, rng: np.random.Generator) -> np.ndarray:
    if isinstance(phase, Loading):
        return rng.uniform(phase.low_ms, phase.high_ms, phase.frames)
    if isinstance(phase, WarmUp):
        planned = np.linspace(phase.from_ms, phase.to_ms, phase.frames)
    else:
        planned = np.full(phase.frames, float(phase.ms))
    # Clip so a wild draw can never make a frame zero or negative.
    return planned * np.clip(1 + rng.normal(0, phase.wobble, phase.frames), 0.5, 1.5)
