"""The ask agent's tools and number check (D85 to D87). No model calls."""

import time
from datetime import datetime, timezone

import psycopg
import pytest

from perfhound import analytics, db
from perfhound.analytics import compare_tool, mark, numbers_in, reader_connect, report_tool, run_sql, unverified

# ------------------------------------------------------------------ number check (no database)

RESULT = "subject | ttft_mean_ms\nvllm@0.23.0 | 267.412\nvllm@0.24.0 | 238.276\nchange B vs A -10.90%, 95% range -12.01% to -9.75%"


def test_quoted_and_rounded_numbers_pass():
    reply = "0.24.0 cut the first token from 267.4 to 238 ms, about 10.9% faster (range 9.75% to 12.01%)."
    assert unverified(reply, [RESULT]) == []


def test_a_number_worked_out_in_the_head_fails():
    assert unverified("0.24 was about 15% faster", [RESULT]) == ["15"]
    assert unverified("about 12% faster", [RESULT]) == []  # 12 is the range end -12.01, rounded: allowed
    assert unverified("a gap of 29.1 ms", [RESULT]) == ["29.1"]  # 267.4 - 238.3, never shown by a tool


def test_too_precise_fails():
    # 10.9 is fine for -10.90, but 10.93 claims a digit nobody measured
    assert unverified("10.93% faster", [RESULT]) == ["10.93"]


def test_versions_must_match_exactly():
    assert unverified("0.24.0 and 0.24 beat 0.23.0", [RESULT]) == []
    assert unverified("0.25.0 was faster", [RESULT]) == ["0.25.0"]


def test_numbers_in_the_question_count():
    assert unverified("at 4 users, 238 ms", [RESULT, "first token at 4 users?"]) == []


def test_hashes_and_dates_are_not_split_into_numbers():
    assert [n.text for n in numbers_in("commit c4fd979 on 2026-12-17")] == ["2026"]


def test_marking():
    assert mark("about 15% faster", ["15"]) == "about 15 [not in results]% faster"


# ------------------------------------------------------------------ tools (real local Postgres)

@pytest.fixture()
def reader(conn):
    r = reader_connect()
    yield r
    r.close()


def _runs(conn, subject, values):
    machine = db.upsert_machine(conn, {"cpu": "test"})
    exp = db.get_or_create_experiment(conn, "ask-test", "sweep")
    now = datetime.now(timezone.utc)
    ids = []
    for i, v in enumerate(values):
        ids.append(db.save_inference_run(
            conn, db.RunRecord(exp, machine, "inference", subject, {"concurrency": 4}, {}, i, now, now, 1.0),
            [], {"ttft_mean_ms": v}))
    conn.commit()
    return ids


def test_reads_work(conn, reader):
    _runs(conn, "vllm@0.23.0", [267.0, 268.0])
    out = run_sql(reader, "SELECT subject, count(*) FROM runs GROUP BY subject")
    assert not out.is_error and "vllm@0.23.0 | 2" in out.text


@pytest.mark.parametrize("sql", [
    "DELETE FROM runs",
    "WITH x AS (DELETE FROM runs RETURNING *) SELECT * FROM x",  # fools a text check, not Postgres
    "INSERT INTO experiments (name, kind) VALUES ('x', 'y')",
    "DROP TABLE runs",
    "SET default_transaction_read_only = off",  # even if it switches this off...
])
def test_writes_are_refused_by_postgres(conn, reader, sql):
    ids = _runs(conn, "vllm@0.23.0", [267.0, 268.0])
    run_sql(reader, sql)
    out = run_sql(reader, "DELETE FROM runs")  # ...the user still may not delete
    assert out.is_error
    assert conn.execute("SELECT count(*) FROM runs").fetchone()[0] == len(ids)


def test_one_statement_at_a_time(reader):
    out = run_sql(reader, "SELECT 1; SELECT 2")
    assert out.is_error and "one statement" in out.text


def test_slow_queries_are_stopped(conn):
    r = reader_connect(timeout_s=0.5)
    start = time.monotonic()
    out = run_sql(r, "SELECT pg_sleep(10)")
    assert out.is_error and "QueryCanceled" in out.text
    assert time.monotonic() - start < 3
    r.close()


def test_at_most_max_rows_come_back(reader):
    out = run_sql(reader, "SELECT generate_series(1, 1000)")
    assert out.text.count("\n") == analytics.MAX_ROWS + 1 and "stopped at 200 rows" in out.text


def test_compare_tool_gives_the_welch_verdict(conn, reader):
    a = _runs(conn, "vllm@0.23.0", [267.0, 268.5, 266.2, 267.8])
    b = _runs(conn, "vllm@0.24.0", [238.1, 239.0, 237.5, 238.6])
    out = compare_tool(reader, a, b, "ttft_mean_ms")
    assert "REAL: better" in out.text and "95% range" in out.text
    assert compare_tool(reader, a[:1], b, "ttft_mean_ms").is_error  # one run is not enough


def test_report_tool(conn, reader):
    out = report_tool(reader, "no-such-experiment")
    assert out.is_error and "no experiment called" in out.text


def test_the_reader_cannot_become_someone_else(conn, reader):
    with pytest.raises(psycopg.Error):
        reader.execute(f"SET ROLE {conn.info.user}")  # the owner of the tables


def test_number_spans_find_each_checked_number_once():
    from perfhound.analytics import number_spans

    text = "vllm@0.24.0 cut first token from 230.0 to 203.7 ms (-11.44%) over 1,200 runs."
    assert [t for _, _, t in number_spans(text)] == ["0.24.0", "230.0", "203.7", "-11.44", "1,200"]
    assert all(text[a:b] == t for a, b, t in number_spans(text))
