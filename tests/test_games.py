"""Game captures into the database (D80), against a real local Postgres (skipped if none)."""

import numpy as np
import pytest

from perfhound import db
from perfhound.framegen import Loading, Scene, Stutter, generate
from perfhound.frames import capture_metrics
from perfhound.games import import_capture


def frameview_file(tmp_path, frame_ms, dropped_every=0, name="cap.csv"):
    lines = ["Application,GPU,CPU,Dropped,MsBetweenPresents,MsBetweenDisplayChange"]
    for i, ms in enumerate(frame_ms):
        gone = dropped_every and i % dropped_every == 0
        lines.append(f"game.exe,RTX 4070,Ryzen 7,{int(bool(gone))},{float(ms)!r},{0 if gone else 16.7}")
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return p


def test_a_capture_becomes_a_game_run_with_metrics_and_frames(conn, tmp_path):
    cap = generate([Loading(50), Scene(2_000, 10.0)], [Stutter(1_000, 50.0)], seed=5)
    path = frameview_file(tmp_path, cap.frame_ms, dropped_every=10)

    run_id, log, metrics = import_capture(conn, path, "games-test", settings={"preset": "high"})

    workload, subject, config, machine = conn.execute(
        "SELECT r.workload, r.subject, r.config, m.info FROM runs r JOIN machines m ON m.id = r.machine_id"
        " WHERE r.id = %s", (run_id,)).fetchone()
    assert (workload, subject) == ("game", "game.exe")
    assert config == {"tool": "presentmon1", "preset": "high"}
    assert machine == {"from_capture": True, "gpu": "RTX 4070", "cpu": "Ryzen 7"}

    stored = dict(conn.execute("SELECT name, value FROM run_metrics WHERE run_id = %s", (run_id,)).fetchall())
    assert stored == pytest.approx(metrics)
    assert stored["dropped_pct"] == pytest.approx(10.0)
    assert "display_avg_fps" in stored

    frame_ms, display_ms, dropped = db.load_game_frames(conn, run_id)
    assert np.allclose(frame_ms, cap.frame_ms, rtol=1e-6)  # stored as 4-byte floats
    assert len(display_ms) == 2_050 and dropped == 205  # raw: all frames, loading included
    assert sum(np.isnan(display_ms)) == 205  # never-shown frames are NaN, lined up with the frames


def test_stored_frames_give_back_the_same_numbers(conn, tmp_path):
    # The point of keeping raw frames: recomputing from the database matches the import.
    cap = generate([Scene(3_000, 8.0)], [Stutter(2_000, 40.0)], seed=6)
    run_id, _, metrics = import_capture(conn, frameview_file(tmp_path, cap.frame_ms), "games-test")
    frame_ms, display_ms, dropped = db.load_game_frames(conn, run_id)
    again = capture_metrics(np.array(frame_ms), np.array(display_ms))
    assert again == pytest.approx(metrics, rel=1e-5)
    assert again["stutter_count"] == 1


def test_mangohud_capture_has_no_display_numbers(conn, tmp_path):
    p = tmp_path / "mh.csv"
    p.write_text("os,cpu,gpu\nLinux,Ryzen 3,Vega\nfps,frametime\n" + "60,16667\n" * 30)
    run_id, log, metrics = import_capture(conn, p, "games-test", game="glxgears")
    assert "display_avg_fps" not in metrics
    frame_ms, display_ms, _ = db.load_game_frames(conn, run_id)
    assert display_ms is None and frame_ms[0] == pytest.approx(16.667)
    subject, machine = conn.execute(
        "SELECT r.subject, m.info FROM runs r JOIN machines m ON m.id = r.machine_id WHERE r.id = %s",
        (run_id,)).fetchone()
    assert subject == "glxgears" and machine["cpu"] == "Ryzen 3"


def test_a_file_without_an_application_needs_a_game_name(conn, tmp_path):
    p = tmp_path / "mh.csv"
    p.write_text("fps,frametime\n" + "60,16.7\n" * 5)
    with pytest.raises(ValueError, match="which game"):
        import_capture(conn, p, "games-test")


def test_loading_is_left_out_of_the_metrics_but_kept_in_the_frames(conn, tmp_path):
    cap = generate([Loading(300), Scene(3_000, 10.0)], seed=7)
    run_id, _, metrics = import_capture(conn, frameview_file(tmp_path, cap.frame_ms, dropped_every=10), "games-test")
    assert metrics["avg_fps"] == pytest.approx(100, rel=0.01)  # about 63 with loading left in
    assert metrics["frames"] == 3_000
    assert metrics["dropped_pct"] == pytest.approx(10.0, abs=0.5)
    env = conn.execute("SELECT env FROM runs WHERE id = %s", (run_id,)).fetchone()[0]
    assert env["trim_start_frame"] == 300 and env["trim_settled"] is True
    frame_ms, _, _ = db.load_game_frames(conn, run_id)
    assert len(frame_ms) == 3_300  # every frame stored, loading included
