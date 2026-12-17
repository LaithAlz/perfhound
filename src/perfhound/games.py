"""Bring a game capture file into the database (D80).

One capture becomes one run with workload 'game':
  subject   the game (the application name in the file, unless given)
  config    what was chosen for this capture: the tool, plus any settings given
            (resolution, quality preset...), so captures with the same settings group together
  machine   what the file says about the PC (FrameView and MangoHud record cpu and gpu);
            the capture was made on that PC, not on the machine importing it
  env       the source file name
  metrics   capture_metrics: fps, both kinds of lows, stutters, and the shown-frame numbers
  frames    the raw frame times, in game_frames

Not trimmed yet: loading and warm-up are still in the numbers until auto-trim exists.
The raw frames are stored so those numbers can be recomputed then.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from perfhound import db
from perfhound.captures import FrameLog, read_capture
from perfhound.frames import capture_metrics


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
    metrics = capture_metrics(log.frame_ms, log.display_ms, log.dropped)

    # The file's own clock is unknown; the file's save time is the best guess for when it ended.
    finished = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    duration = metrics["duration_s"]
    run = db.RunRecord(
        experiment_id=db.get_or_create_experiment(conn, experiment, "game"),
        machine_id=db.upsert_machine(conn, {"from_capture": True, **log.machine}),
        workload="game",
        subject=subject,
        config={"tool": log.tool, **(settings or {})},
        env={"source_file": path.name},
        repeat_idx=repeat,
        started_at=finished - timedelta(seconds=duration),
        finished_at=finished,
        wall_s=duration,
    )
    return db.save_game_run(conn, run, log, metrics), log, metrics
