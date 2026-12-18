"""Postgres access: migrations and writes.

Writes happen only between runs, never during a measured phase, so database work
cannot perturb the numbers it is storing.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from typing import Any, Iterable

import psycopg
from psycopg.types.json import Jsonb

DEFAULT_DSN = "postgresql:///perfhound"


def dsn() -> str:
    return os.environ.get("PERFHOUND_DSN", DEFAULT_DSN)


def connect(conninfo: str | None = None) -> psycopg.Connection:
    return psycopg.connect(conninfo or dsn())


def stable_hash(obj: Any, length: int = 16) -> str:
    """Hash of canonical JSON: same content, same hash, regardless of key order."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:length]


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply any migration files not yet recorded. Each file runs in its own transaction."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
    )
    conn.commit()
    applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
    files = sorted(
        (f for f in resources.files("perfhound.migrations").iterdir() if f.name.endswith(".sql")),
        key=lambda f: f.name,
    )
    newly_applied = []
    for f in files:
        version = f.name.removesuffix(".sql")
        if version in applied:
            continue
        with conn.transaction():
            conn.execute(f.read_text())
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
        newly_applied.append(version)
    return newly_applied


def upsert_machine(conn: psycopg.Connection, info: dict) -> int:
    fingerprint = stable_hash(info)
    row = conn.execute(
        "INSERT INTO machines (fingerprint, info) VALUES (%s, %s)"
        " ON CONFLICT (fingerprint) DO UPDATE SET fingerprint = EXCLUDED.fingerprint"
        " RETURNING id",
        (fingerprint, Jsonb(info)),
    ).fetchone()
    conn.commit()
    return row[0]


def get_or_create_experiment(
    conn: psycopg.Connection, name: str, kind: str, notes: str | None = None
) -> int:
    row = conn.execute(
        "INSERT INTO experiments (name, kind, notes) VALUES (%s, %s, %s)"
        " ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id",
        (name, kind, notes),
    ).fetchone()
    conn.commit()
    return row[0]


@dataclass
class RunRecord:
    experiment_id: int
    machine_id: int
    workload: str
    subject: str
    config: dict
    env: dict
    repeat_idx: int
    started_at: datetime
    finished_at: datetime
    wall_s: float


def save_inference_run(
    conn: psycopg.Connection,
    run: RunRecord,
    requests: Iterable[Any],
    metrics: dict[str, float],
) -> int:
    """Store one run, its raw requests and its summary metrics atomically."""
    with conn.transaction():
        run_id = _insert_run(conn, run)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO inference_requests (run_id, idx, warmup, scheduled_offset_ms,"
                " send_lag_ms, ttft_ms, e2e_ms, prompt_tokens, output_tokens, n_chunks, itl_ms, error)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        run_id,
                        r.idx,
                        r.warmup,
                        r.scheduled_offset_ms,
                        r.send_lag_ms,
                        r.ttft_ms,
                        r.e2e_ms,
                        r.prompt_tokens,
                        r.output_tokens,
                        r.n_chunks,
                        r.itl_ms,
                        r.error,
                    )
                    for r in requests
                ],
            )
        _insert_metrics(conn, run_id, metrics)
    return run_id


def _insert_run(conn: psycopg.Connection, run: RunRecord) -> int:
    return conn.execute(
        "INSERT INTO runs (experiment_id, machine_id, workload, subject, config, config_key,"
        " env, repeat_idx, started_at, finished_at, wall_s)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (
            run.experiment_id,
            run.machine_id,
            run.workload,
            run.subject,
            Jsonb(run.config),
            stable_hash(run.config),
            Jsonb(run.env),
            run.repeat_idx,
            run.started_at,
            run.finished_at,
            run.wall_s,
        ),
    ).fetchone()[0]


def _insert_metrics(conn: psycopg.Connection, run_id: int, metrics: dict[str, float]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO run_metrics (run_id, name, value) VALUES (%s, %s, %s)",
            [(run_id, name, value) for name, value in metrics.items()],
        )


def save_game_run(conn: psycopg.Connection, run: RunRecord, log: Any, metrics: dict[str, float]) -> int:
    """Store one game capture (D80): the run, its raw frame times and its summary metrics, atomically."""
    with conn.transaction():
        run_id = _insert_run(conn, run)
        conn.execute(
            "INSERT INTO game_frames (run_id, tool, frame_ms, display_ms, dropped) VALUES (%s, %s, %s, %s, %s)",
            (
                run_id,
                log.tool,
                [float(v) for v in log.frame_ms],
                None if log.display_ms is None else [float(v) for v in log.display_ms],
                log.dropped,
            ),
        )
        _insert_metrics(conn, run_id, metrics)
    return run_id


def load_game_frames(conn: psycopg.Connection, run_id: int) -> tuple[list[float], list[float] | None, int]:
    """The raw frame times of one stored capture: (frame_ms, display_ms, dropped)."""
    row = conn.execute(
        "SELECT frame_ms, display_ms, dropped FROM game_frames WHERE run_id = %s", (run_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"run {run_id} has no stored frames")
    return row[0], row[1], row[2]


def save_bisect_commits(conn: psycopg.Connection, experiment_id: int, commits: list[str]) -> None:
    """Store every commit a bisect searched, oldest first (D98). Saving again replaces."""
    with conn.transaction():
        conn.execute("DELETE FROM bisect_commits WHERE experiment_id = %s", (experiment_id,))
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO bisect_commits (experiment_id, position, commit) VALUES (%s, %s, %s)",
                            [(experiment_id, i, c) for i, c in enumerate(commits)])


def load_bisect_commits(conn: psycopg.Connection, experiment: str) -> list[str]:
    """The commits a bisect searched, oldest first; empty if they were never stored."""
    rows = conn.execute(
        "SELECT b.commit FROM bisect_commits b JOIN experiments e ON e.id = b.experiment_id"
        " WHERE e.name = %s ORDER BY b.position", (experiment,)).fetchall()
    return [c for (c,) in rows]
