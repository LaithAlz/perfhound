"""`perfhound report`: the numbers on the decisions page, rebuilt from stored runs.

Most tests use small hand-made runs whose answers we know; one goes through the
database to check the reading side.
"""

from datetime import UTC, datetime, timedelta

import pytest

from perfhound import db
from perfhound.report import (
    Run,
    bisect_report,
    format_bisect,
    format_turns,
    report,
    turns_report,
    version_order,
)

T0 = datetime(2026, 12, 16, tzinfo=UTC)


def run(minute, arm=None, load=1.0, workload="inference", subject=None, **values):
    env = values.pop("env", {}) | ({"arm": arm} if arm else {})
    return Run(id=minute, workload=workload, subject=subject or f"vllm@{arm}", load=load if workload == "inference" else None,
               env=env, metrics=values, gpu="NVIDIA A10 (OCI)", started_at=T0 + timedelta(minutes=minute))


# ------------------------------------------------------------------ turns

def test_versions_sort_as_numbers_with_flags_after():
    assert version_order(["0.13.0 --no-async-scheduling", "0.9.0", "0.13.0", "0.2.0"]) == [
        "0.2.0", "0.9.0", "0.13.0", "0.13.0 --no-async-scheduling"]
    assert version_order(["B", "A"]) == ["A", "B"]


def _sweep_runs(order_effect_pct=0.0):
    """3 versions x 3 rounds; v3 is 10% slower per token. Small wobble so ranges are real."""
    runs, minute = [], 0
    base = {"v1": 30.0, "v2": 30.0, "v3": 33.0}
    wobble = [0.0, 0.03, -0.03]
    for rnd in range(3):
        order = ["v1", "v2", "v3"][rnd:] + ["v1", "v2", "v3"][:rnd]  # each version goes first once
        for place, arm in enumerate(order):
            tpot = base[arm] * (1 + wobble[rnd] / 100) * (1 + (order_effect_pct / 100 if place == 0 else 0))
            runs.append(run(minute, arm, tpot_p50_ms=tpot, ttft_p50_ms=50.0 + rnd * 0.1, output_tok_s=1000 / tpot,
                            env={"position": place, "round": rnd,
                                 "gpu_start": {"temp_c": 60.0}, "gpu_end": {"temp_c": 70.0, "clock_mhz": 1700.0}}))
            minute += 1
    return runs


def test_turns_report_finds_the_slower_version_and_only_that():
    rep = turns_report(_sweep_runs())
    assert rep.arms == ["v1", "v2", "v3"] and rep.loads == [1.0]
    verdicts = {(a, b): dict(results)["tpot_p50_ms"].clear for _, a, b, results in rep.neighbours}
    assert verdicts == {("v1", "v2"): False, ("v2", "v3"): True}
    assert dict(rep.first_last[0][1])["tpot_p50_ms"].change_pct == pytest.approx(10.0, abs=0.1)
    assert rep.temps["v1"] == (60.0, 70.0, 1700.0)


def test_order_check_is_relative_to_each_arm():
    # No order effect: every place in the round sits on its arm's average,
    # even though the slow version v3 went first in one round.
    flat = turns_report(_sweep_runs()).by_position
    assert all(abs(v) < 0.05 for v in flat.values())
    # Going first costs 1%: place #1 stands out, by about 2/3 of 1% (1% minus its share of the average).
    tilted = turns_report(_sweep_runs(order_effect_pct=1.0)).by_position
    assert tilted[(1.0, 0)] == pytest.approx(0.67, abs=0.05)
    assert tilted[(1.0, 1)] < 0 and tilted[(1.0, 2)] < 0


def test_old_ab_runs_without_arm_still_work_and_text_names_medians():
    runs = [run(i, load=4.0, subject="vllm@0.34.0" if i % 2 == 0 else "vllm@0.35.0",
                env={"ab_arm": "AB"[i % 2]}, tpot_p50_ms=35.0 + (i % 2) * 0.1 + i * 0.001,
                ttft_p50_ms=250.0, output_tok_s=100.0) for i in range(6)]
    rep = turns_report(runs)
    assert rep.arms == ["A", "B"] and rep.labels == {"A": "vllm@0.34.0", "B": "vllm@0.35.0"}
    text = format_turns(rep)
    assert "A (vllm@0.34.0)" in text and "tpot_p50" in text


# ------------------------------------------------------------------ bisect

def _bisect_runs(record_metric=True):
    """Ends 40 (old) and 30 (new); commits c1 (old) and c2 (new) tested; then a confirmation."""
    runs, minute = [], 0
    plan = [("old", "old_end", [40.0, 40.2, 39.8]), ("new", "new_end", [30.0, 30.2, 29.8]),
            ("c1", "step", [40.1, 39.9, 40.0]), ("c2", "step", [30.1, 29.9, 30.0]),
            ("c1", "confirm_before", [80.0, 80.4, 79.6]), ("c2", "confirm_culprit", [60.0, 60.4, 59.6])]
    for commit, role, values in plan:
        tag = {"bisect_commit": commit, "bisect_role": role} | ({"bisect_metric": "tpot_mean_ms"} if record_metric else {})
        runs.append(run(minute, workload="startup", subject=f"vllm@{commit}", env=tag, ready_s=90.0))
        minute += 1
        for v in values:
            load = 4.0 if role.startswith("confirm") else 1.0
            runs.append(run(minute, load=load, subject=f"vllm@{commit}", env=tag, tpot_mean_ms=v, ttft_mean_ms=v * 7))
            minute += 1
    return runs


def test_bisect_report_relabels_each_commit_and_confirms_the_culprit():
    rep = bisect_report(_bisect_runs())
    assert [(t.commit, t.role, t.label) for t in rep.tested][:4] == [
        ("old", "old_end", None), ("new", "new_end", None), ("c1", "step", "old"), ("c2", "step", "new")]
    assert rep.culprit == "c2" and rep.load == 1.0 and rep.confirm_load == 4.0
    assert dict(rep.confirm)["tpot_mean_ms"].change_pct == pytest.approx(-25.0)
    # the second start of c1 (the confirmation) keeps its own runs, not the step's
    assert [t.values for t in rep.tested if t.role == "confirm_before"] == [[80.0, 80.4, 79.6]]
    assert "culprit: c2" in format_bisect(rep)


def test_older_bisects_need_the_measure_named():
    with pytest.raises(ValueError, match="pass --metric"):
        bisect_report(_bisect_runs(record_metric=False))
    assert bisect_report(_bisect_runs(record_metric=False), "tpot_mean_ms").culprit == "c2"


# ------------------------------------------------------------------ through the database

def test_report_reads_a_stored_sweep_and_refuses_other_kinds(conn):
    machine = db.upsert_machine(conn, {"gpus": [{"name": "NVIDIA A10"}], "cloud": "CLOUD_PROVIDER_OCI"})
    sweep = db.get_or_create_experiment(conn, "report-test", "sweep")
    for r in _sweep_runs():
        db.save_inference_run(conn, db.RunRecord(
            experiment_id=sweep, machine_id=machine, workload="inference", subject=r.subject,
            config={"concurrency": r.load}, env=r.env, repeat_idx=0, started_at=r.started_at,
            finished_at=r.started_at, wall_s=1.0), [], r.metrics)
    db.get_or_create_experiment(conn, "report-test-noise", "noise")
    conn.commit()

    text = report(conn, "report-test")
    assert "NVIDIA A10 (OCI)" in text and "v2 -> v3" in text and "REAL: worse" in text
    with pytest.raises(ValueError, match="'noise' study"):
        report(conn, "report-test-noise")
    with pytest.raises(ValueError, match="no experiment called"):
        report(conn, "never-ran")
