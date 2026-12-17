import numpy as np
import pytest

from perfhound.captures import read_capture


def write(tmp_path, text, name="cap.csv"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_frameview_keeps_both_clocks_and_counts_dropped(tmp_path):
    p = write(
        tmp_path,
        "Application,Dropped,MsBetweenPresents,MsBetweenDisplayChange\n"
        "game.exe,0,10.0,16.7\n"
        "game.exe,1,10.0,0\n"  # made, never shown
        "game.exe,0,10.0,16.6\n",
    )
    log = read_capture(p)
    assert log.tool == "presentmon1" and log.app == "game.exe"
    assert list(log.frame_ms) == [10.0, 10.0, 10.0]
    np.testing.assert_array_equal(log.display_ms, [16.7, np.nan, 16.6])  # lined up with the frames
    assert log.dropped == 1


def test_presentmon2_marks_dropped_frames_with_na(tmp_path):
    p = write(
        tmp_path,
        "Application,ProcessID,FrameTime,DisplayedTime\n"
        "game.exe,42,8.0,16.7\n"
        "game.exe,42,8.0,NA\n"
        "game.exe,42,8.0,16.7\n",
    )
    log = read_capture(p)
    assert log.tool == "presentmon2"
    np.testing.assert_array_equal(log.display_ms, [16.7, np.nan, 16.7])
    assert log.dropped == 1


def test_presentmon_without_display_column(tmp_path):
    p = write(tmp_path, "Application,msBetweenPresents\ngame.exe,10\ngame.exe,12\n")  # lower case m
    log = read_capture(p)
    assert list(log.frame_ms) == [10.0, 12.0]
    assert log.display_ms is None and log.dropped == 0


@pytest.mark.parametrize("frametime, expected", [("16773", 16.773), ("16.773", 16.773)])
def test_mangohud_microseconds_or_milliseconds(tmp_path, frametime, expected):
    p = write(
        tmp_path,
        "os,cpu,gpu\nLinux,Ryzen,Radeon\n"  # machine details above the header
        f"fps,frametime,cpu_load\n59.98,{frametime},27\n59.98,{frametime},27\n",
    )
    log = read_capture(p)
    assert log.tool == "mangohud" and log.display_ms is None
    assert log.frame_ms[0] == pytest.approx(expected)


def test_a_row_with_extra_fields_stops_the_read_and_names_the_line(tmp_path):
    p = write(tmp_path, "fps,frametime,cpu_load\n100,10,25\n1,1000,10,25\n")
    with pytest.raises(ValueError, match="line 3 has 4 fields"):
        read_capture(p)


def test_a_bad_frame_time_names_the_line(tmp_path):
    p = write(tmp_path, "Application,MsBetweenPresents\ngame.exe,10\ngame.exe,NA\n")
    with pytest.raises(ValueError, match="line 3"):
        read_capture(p)


def test_several_applications_need_a_choice(tmp_path):
    p = write(tmp_path, "Application,MsBetweenPresents\ngame.exe,10\ndwm.exe,16\ngame.exe,11\n")
    with pytest.raises(ValueError, match="several applications"):
        read_capture(p)
    log = read_capture(p, app="game.exe")
    assert list(log.frame_ms) == [10.0, 11.0] and log.app == "game.exe"


def test_a_summary_file_is_not_a_capture(tmp_path):
    p = write(tmp_path, '"Capture","Metric","FPS"\n"ac-117","msBetweenPresents","116.9"\n')
    with pytest.raises(ValueError, match="no frame-time column"):
        read_capture(p)


def test_reads_back_what_the_generator_wrote(tmp_path):
    from perfhound.framegen import Scene, generate

    cap = generate([Scene(500, 10.0)], seed=4)
    lines = ["Application,MsBetweenPresents"] + [f"game.exe,{float(v)!r}" for v in cap.frame_ms]
    log = read_capture(write(tmp_path, "\n".join(lines) + "\n"))
    assert np.array_equal(log.frame_ms, cap.frame_ms)
