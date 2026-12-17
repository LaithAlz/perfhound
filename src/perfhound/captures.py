"""Read frame-time captures from PresentMon, FrameView and MangoHud CSV files (D79).

Two clocks (D79): the time between presents (the game finishing frames) is the main
frame time, since every tool records it. The time between frames shown on screen is
kept as well when the tool records it, one value per frame lined up with the frame
times, and NaN for a frame that was made but never shown (dropped). Lined up, so cutting
off the loading screen cuts both lists at the same frame.

What each tool writes (column names are matched ignoring case):
  PresentMon 1, FrameView   MsBetweenPresents, MsBetweenDisplayChange, and Dropped = 1
                            for a frame never shown. FrameView is built on PresentMon
                            and keeps these columns.
  PresentMon 2              FrameTime, DisplayedTime (NA or 0 for a frame never shown).
                            Also has an Application column, which tells it from MangoHud.
  MangoHud                  A few lines about the machine, then fps,frametime,...
                            No display column. Older versions write frametime in
                            microseconds (16773 = 16.8 ms), so the unit is worked out
                            from the fps column: 1000 / fps must match the frame time.

Strict on purpose: a row with a different number of fields from the header, or a frame
time that is not a positive number, stops the read and names the line. Skipping it
could silently drop the one stutter that matters.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FrameLog:
    tool: str  # "presentmon1" (also FrameView), "presentmon2" or "mangohud"
    frame_ms: np.ndarray  # time between presents, one per frame
    display_ms: np.ndarray | None  # per frame: time between frames shown, NaN if never shown;
                                   # None if the tool lacks it
    dropped: int  # frames made but never shown (0 when the tool can't tell)
    app: str | None
    machine: dict = field(default_factory=dict)  # what the file says about the PC: cpu, gpu...


# Machine details some files carry: FrameView per row, MangoHud in the lines above the header.
_MACHINE_KEYS = ("os", "cpu", "gpu", "driver", "kernel", "ram", "resolution")


# tool -> (frame column, display column or None); lower case
_COLUMNS = {
    "presentmon1": ("msbetweenpresents", "msbetweendisplaychange"),
    "presentmon2": ("frametime", "displayedtime"),
    "mangohud": ("frametime", None),
}


def read_capture(path: str | Path, app: str | None = None) -> FrameLog:
    """Read one capture. When it holds several applications, `app` picks one."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = list(csv.reader(f))

    at = _header_line(lines)
    header = [name.strip().lower() for name in lines[at]]
    tool = _tool(header)
    frame_col, display_col = _COLUMNS[tool]

    rows = []
    for i, row in enumerate(lines[at + 1 :], start=at + 2):  # i = line number in the file
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"{path}: line {i} has {len(row)} fields, the header has {len(header)}")
        rows.append((i, dict(zip(header, row))))
    if not rows:
        raise ValueError(f"{path}: no frames after the header")

    rows = _one_app(rows, app, path)
    frame_ms = np.array([_frame_time(r[frame_col], i, path) for i, r in rows])
    if tool == "mangohud":
        frame_ms = frame_ms / _mangohud_scale(frame_ms, [r.get("fps") for _, r in rows])

    display_ms, dropped = None, 0
    if display_col in header:
        shown = [_number(r[display_col]) for _, r in rows]
        if "dropped" in header:
            # A shown frame with no time (the very first can read 0) is treated as not shown.
            gone = [r["dropped"].strip() == "1" or not (v > 0) for (_, r), v in zip(rows, shown)]
        else:
            gone = [not (v > 0) for v in shown]  # NA or 0 means never shown
        display_ms = np.array([math.nan if g else v for v, g in zip(shown, gone)])
        dropped = int(sum(gone))

    apps = {r.get("application") for _, r in rows}
    machine = _machine(lines[:at], rows[0][1])
    return FrameLog(tool, frame_ms, display_ms, dropped, apps.pop() if len(apps) == 1 else None, machine)


def _machine(above_header: list[list[str]], first_row: dict) -> dict:
    found = {k: first_row[k] for k in _MACHINE_KEYS if k in first_row}
    if len(above_header) >= 2:  # MangoHud: a row of names, then a row of values
        names, values = above_header[-2], above_header[-1]
        found |= {n.strip().lower(): v for n, v in zip(names, values) if n.strip().lower() in _MACHINE_KEYS}
    return {k: v.strip() for k, v in found.items() if v.strip() and v.strip() != "NA"}


def _header_line(lines: list[list[str]]) -> int:
    """MangoHud puts machine details above the header, so look for it near the top.

    A header holds names only: a line that also has numbers is data, such as a summary
    file whose rows mention "msBetweenPresents" as a value.
    """
    for at, row in enumerate(lines[:20]):
        names = {name.strip().lower() for name in row}
        if names & {"msbetweenpresents", "frametime"} and not any(_is_number(n) for n in row):
            return at
    raise ValueError("no frame-time column (MsBetweenPresents or FrameTime) found")


def _tool(header: list[str]) -> str:
    if "msbetweenpresents" in header:
        return "presentmon1"
    return "presentmon2" if "application" in header else "mangohud"


def _one_app(rows, app, path):
    apps = sorted({r.get("application", "") for _, r in rows})
    if app is not None:
        rows = [(i, r) for i, r in rows if r.get("application") == app]
        if not rows:
            raise ValueError(f"{path}: no frames from {app!r}; it has {apps}")
    elif len(apps) > 1:
        raise ValueError(f"{path}: frames from several applications {apps}; pick one with app=")
    return rows


def _is_number(text: str) -> bool:
    return math.isfinite(_number(text))


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan  # NA, empty


def _frame_time(text: str, line: int, path) -> float:
    value = _number(text)
    if not (value > 0 and math.isfinite(value)):
        raise ValueError(f"{path}: line {line} has frame time {text!r}, not a positive number")
    return value


def _mangohud_scale(frame_time: np.ndarray, fps_column: list[str | None]) -> float:
    """1 if frametime is in milliseconds, 1000 if in microseconds."""
    fps = np.array([_number(v) if v is not None else math.nan for v in fps_column])
    fps = fps[np.isfinite(fps) & (fps > 0)]
    typical = float(np.median(frame_time))
    if fps.size == 0:  # no fps column: a typical frame over 1000 ms is not believable
        return 1000.0 if typical > 1000 else 1.0
    expected_ms = 1000 / float(np.median(fps))
    return min((1.0, 1000.0), key=lambda scale: abs(math.log(typical / scale / expected_ms)))
