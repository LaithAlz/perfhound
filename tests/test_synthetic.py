"""The synthetic game study (D101) goes through the real import path and the report finds its answer."""

import pytest

from perfhound.compare import verdict
from perfhound.report import game_report, load_experiment
from perfhound.synthetic import answer_key, import_study


def test_the_report_recovers_the_planted_answer(conn, tmp_path):
    ids = import_study(conn, tmp_path, "games-synth-test", per_driver=5, seed=1)
    assert len(ids) == 10

    _, runs = load_experiment(conn, "games-synth-test")
    rep = game_report(runs)
    assert rep.setups == ["Synthetic Racer driver=A", "Synthetic Racer driver=B"]
    assert rep.unsettled == []  # auto-trim found the gameplay in every capture

    results = dict(rep.versus_first[0][1])
    fps = results["avg_fps"]
    assert verdict("avg_fps", fps) == "REAL: worse"
    assert fps.change_pct == pytest.approx(answer_key()["avg_fps_change_pct"], abs=1.0)  # planted: -4.76%
    assert verdict("stutters_per_min", results["stutters_per_min"]) == "REAL: worse"  # 1 vs 4 per capture

    (info,) = conn.execute("SELECT info FROM experiments WHERE name = 'games-synth-test'").fetchone()
    assert info["synthetic"] is True and info["answer_key"]["captures_per_driver"] == 5
