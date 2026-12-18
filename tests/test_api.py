"""The JSON API (D92) against a real local Postgres (skipped if none). No model calls."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from perfhound import db
from perfhound.api import create_app

T0 = datetime(2026, 12, 18, tzinfo=timezone.utc)


@pytest.fixture()
def client(conn):
    return TestClient(create_app(ask_fn=lambda q: SimpleNamespace(
        text=f"echo: {q}", steps=[], unverified=[], stopped=False, calls=1,
        tokens={"input": 10, "output": 5, "cache_read": 0, "cache_write": 0}, cost_usd=0.0)))


def _save(conn, exp, workload, subject, config, env, metrics, minute):
    machine = db.upsert_machine(conn, {"gpus": [{"name": "NVIDIA A10"}]})
    at = T0 + timedelta(minutes=minute)
    return db.save_inference_run(conn, db.RunRecord(exp, machine, workload, subject, config, env, 0, at, at, 1.0),
                                 [], metrics)


@pytest.fixture()
def sweep(conn):
    """Four versions at 4 users; first token jumps up at 0.14 (12 runs, 3 each)."""
    exp = db.get_or_create_experiment(conn, "sweep-test", "sweep")
    levels = {"0.13.0": 200.0, "0.14.0": 225.0, "0.15.0": 226.0, "0.16.0": 224.0}
    minute = 0
    for rep in range(3):
        for arm, level in levels.items():
            minute += 1
            _save(conn, exp, "inference", f"vllm@{arm}", {"concurrency": 4.0}, {"arm": arm},
                  {"ttft_mean_ms": level + rep, "tpot_p50_ms": 35.0 + rep * 0.1}, minute)
    conn.commit()


def test_experiments_lists_every_study(client, sweep):
    body = client.get("/api/experiments").json()
    assert [(e["name"], e["kind"], e["runs"], e["gpus"]) for e in body] == [("sweep-test", "sweep", 12, ["NVIDIA A10"])]


def test_sweep_gives_versions_in_order_with_ranges_and_the_change_point(client, sweep):
    body = client.get("/api/sweeps/sweep-test", params={"metric": "ttft_mean_ms"}).json()
    (load,) = body["loads"]
    assert load["load"] == 4.0
    assert [a["arm"] for a in load["arms"]] == ["0.13.0", "0.14.0", "0.15.0", "0.16.0"]
    first = load["arms"][0]
    assert first["n"] == 3 and first["mean"] == pytest.approx(201.0) and first["low"] < 201 < first["high"]
    (cp,) = load["change_points"]
    assert (cp["after_arm"], cp["arm"], cp["inside_a_version"]) == ("0.13.0", "0.14.0", False)
    assert [n["verdict"] for n in load["neighbours"]][0] == "REAL: worse"


def test_wrong_kind_and_missing_studies(client, sweep):
    assert client.get("/api/bisects/sweep-test").status_code == 400
    assert client.get("/api/sweeps/no-such-study").status_code == 404


def test_bisect_endpoint(client, conn):
    exp = db.get_or_create_experiment(conn, "bisect-test", "bisect")
    plan = [("aaa", "old_end", [10.0, 10.1, 9.9]), ("fff", "new_end", [12.0, 12.1, 11.9]),
            ("ccc", "step", [12.0, 11.9, 12.1]), ("bbb", "step", [10.0, 10.05, 9.95]),
            ("bbb", "confirm_before", [10.0, 10.1, 9.9]), ("ccc", "confirm_culprit", [12.0, 12.1, 11.9])]
    minute = 0
    for commit, role, values in plan:
        minute += 1
        _save(conn, exp, "startup", f"vllm@{commit}", {}, {"bisect_commit": commit, "bisect_role": role},
              {"ready_s": 60.0}, minute)
        for v in values:
            minute += 1
            _save(conn, exp, "inference", f"vllm@{commit}", {"concurrency": 1.0},
                  {"bisect_commit": commit, "bisect_role": role, "bisect_metric": "tpot_mean_ms"},
                  {"tpot_mean_ms": v, "ttft_mean_ms": v * 5}, minute)
    conn.commit()
    body = client.get("/api/bisects/bisect-test").json()
    assert body["culprit"] == "ccc" and body["steps"] == 2
    assert [(t["step"], t["commit"], t["label"]) for t in body["tested"] if t["role"] == "step"] == \
        [(1, "ccc", "new"), (2, "bbb", "old")]
    assert body["confirm"][0]["verdict"] == "REAL: worse"
    assert body["commits"] == 0 and body["narrowing"] == []  # no commit list stored: no positions

    # With the searched list stored (D98), each test gets its position and the window shrinks.
    db.save_bisect_commits(conn, exp, ["aaa", "bbb", "ccc", "ddd", "eee", "fff"])
    conn.commit()
    body = client.get("/api/bisects/bisect-test").json()
    assert (body["commits"], body["culprit_position"]) == (6, 2)
    assert [(n["position"], n["suspects"]) for n in body["narrowing"]] == [(2, 2), (1, 1)]


def test_ask_goes_through_the_agent(client):
    body = client.post("/api/ask", json={"question": "is 0.24 faster?"}).json()
    assert body["text"] == "echo: is 0.24 faster?" and body["calls"] == 1


def test_findings_list_every_change_point_with_its_direction(client, sweep):
    body = client.get("/api/findings").json()
    (f,) = body["findings"]  # only first token was recorded as a mean, and it jumped once
    assert (f["experiment"], f["metric"], f["load"]) == ("sweep-test", "ttft_mean_ms", 4.0)
    assert (f["after_arm"], f["arm"], f["inside_a_version"]) == ("0.13.0", "0.14.0", False)
    assert f["better"] is False  # first token went up: slower
    assert f["step"]["verdict"] == "REAL: worse"
    assert f["tiny"] is False and body["matters_pct"] == 1.0  # a big change is not "tiny" (D106)
    assert body["correction"]["tests"] >= 1 and 0 <= f["q_value"] <= 1  # corrected for many tests (D104)
    assert body["steady"] == []  # the other measures were never recorded, so they are skipped, not "steady"


def test_a_capture_serves_every_frame_with_the_trim_and_stutters(client, conn, tmp_path):
    from perfhound.framegen import Loading, Scene, Stutter, generate
    from perfhound.games import import_capture

    def frameview_file(tmp_path, frame_ms, dropped_every):  # a FrameView CSV, every 10th frame never shown
        lines = ["Application,GPU,CPU,Dropped,MsBetweenPresents,MsBetweenDisplayChange"]
        for i, ms in enumerate(frame_ms):
            gone = i % dropped_every == 0
            lines.append(f"game.exe,RTX 4070,Ryzen 7,{int(gone)},{float(ms)!r},{0 if gone else 16.7}")
        (tmp_path / "cap.csv").write_text("\n".join(lines) + "\n")
        return tmp_path / "cap.csv"

    cap = generate([Loading(300), Scene(3_000, 10.0)], [Stutter(2_000, 60.0)], seed=3)
    run_id, _, _ = import_capture(conn, frameview_file(tmp_path, cap.frame_ms, dropped_every=10), "games-test")

    (setup,) = client.get("/api/games/games-test").json()["setups"]
    (c,) = setup["captures"]
    assert c["run_id"] == run_id and c["source_file"] == "cap.csv" and c["trim_start_frame"] > 250

    body = client.get(f"/api/captures/{run_id}").json()
    assert len(body["frame_ms"]) == 3_300  # loading included, so the trace can shade it
    assert abs(body["trim_start_frame"] - 300) <= 30
    assert body["stutters"] == [2_000]  # where it was planted in the whole capture (not ~1,700 into the gameplay)
    assert body["display_ms"][0] is None and body["dropped"] == 330  # never shown: null, not NaN
    assert client.get("/api/captures/999999").status_code == 404
