"""Bring a game capture file into the database (D80).

One capture becomes one run with workload 'game':
  subject   the game (the application name in the file, unless given)
  config    what was chosen for this capture: the tool, plus any settings given
            (resolution, quality preset...), so captures with the same settings group together
  machine   what the file says about the PC (FrameView and MangoHud record cpu and gpu);
            the capture was made on that PC, not on the machine importing it
  env       the source file name, and where auto-trim cut (D81)
  metrics   capture_metrics on the gameplay only: fps, both kinds of lows, stutters,
            and the shown-frame numbers
  frames    the raw frame times, all of them, loading included, in game_frames

Auto-trim (D81) leaves loading and warm-up out of the metrics. If it finds no steady
gameplay, nothing is cut, and env says trim_settled: false so a report can flag it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from perfhound import db
from perfhound.captures import FrameLog, read_capture
from perfhound.frames import capture_metrics
from perfhound.trim import find_gameplay_start


def import_capture(
    conn,
    path: str | Path,
    experiment: str,
    game: str | None = None,
    app: str | None = None,
    settings: dict | None = None,
    repeat: int = 0,
) -> tuple[int, FrameLog, dict[str, float]]:
    """Read, measure and store one capture. Returns (run id, what was read, its metrics)."""
    path = Path(path)
    log = read_capture(path, app)
    subject = game or log.app
    if not subject:
        raise ValueError(f"{path} names no application; say which game it is")
    trim = find_gameplay_start(log.frame_ms)
    display_after = None if log.display_ms is None else log.display_ms[trim.start:]
    metrics = capture_metrics(log.frame_ms[trim.start:], display_after)

    # The file's own clock is unknown; the file's save time is the best guess for when it ended.
    finished = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    duration = metrics["duration_s"]
    run = db.RunRecord(
        experiment_id=db.get_or_create_experiment(conn, experiment, "game"),
        machine_id=db.upsert_machine(conn, {"from_capture": True, **log.machine}),
        workload="game",
        subject=subject,
        config={"tool": log.tool, **(settings or {})},
        env={"source_file": path.name, "trim_start_frame": trim.start, "trim_cut_s": round(trim.cut_s, 3),
             "trim_settled": trim.settled},
        repeat_idx=repeat,
        started_at=finished - timedelta(seconds=duration),
        finished_at=finished,
        wall_s=duration,
    )
    return db.save_game_run(conn, run, log, metrics), log, metrics

