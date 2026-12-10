"""Database round trip against a real local Postgres (skipped if none is running)."""

import os
from datetime import datetime, timezone

import psycopg
import pytest

from perfhound import db
from perfhound.harness.client import RequestResult
from perfhound.noise import analyze

TEST_DB = "perfhound_test"


@pytest.fixture()
def conn(monkeypatch):
    try:
        admin = psycopg.connect("postgresql:///postgres", autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("no local Postgres")
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB}")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
    monkeypatch.setenv("PERFHOUND_DSN", f"postgresql:///{TEST_DB}")
    c = db.connect()
    db.migrate(c)
    yield c
    c.close()


def test_migrate_is_idempotent(conn):
    assert db.migrate(conn) == []


def test_machine_dedup_by_content(conn):
    a = db.upsert_machine(conn, {"cpu": "M5", "cores": 10})
    b = db.upsert_machine(conn, {"cores": 10, "cpu": "M5"})  # same content, different key order
    c = db.upsert_machine(conn, {"cpu": "M5", "cores": 12})
    assert a == b != c


def test_save_run_and_analyze_noise(conn):
    machine = db.upsert_machine(conn, {"cpu": "test"})
    exp = db.get_or_create_experiment(conn, "aa-test", "noise")
    config = {"mode": "closed", "concurrency": 1}
    now = datetime.now(timezone.utc)
    for repeat, ttft in enumerate([100.0, 102.0, 98.0, 101.0]):
        reqs = [
            RequestResult(idx=i, warmup=False, ttft_ms=ttft + i, e2e_ms=ttft + 100, output_tokens=11,
                          n_chunks=11, itl_ms=[10.0] * 10)
            for i in range(3)
        ]
        db.save_inference_run(
            conn,
            db.RunRecord(exp, machine, "inference", "mock", config, {}, repeat, now, now, 1.0),
            reqs,
            {"ttft_p50_ms": ttft, "output_tok_s": 33.0},
        )
    noise, sources = analyze(conn, "aa-test")
    ttft = next(n for n in noise if n.metric == "ttft_p50_ms")
    assert ttft.n_runs == 4
    assert abs(ttft.mean - 100.25) < 1e-9
    assert sources and sources[0].config_label == "closed c=1"
    # Config hash groups the runs: one series, four runs.
    assert conn.execute("SELECT count(DISTINCT config_key), count(*) FROM runs").fetchone() == (1, 4)
