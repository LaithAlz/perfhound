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
        run_id = conn.execute(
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
            cur.executemany(
                "INSERT INTO run_metrics (run_id, name, value) VALUES (%s, %s, %s)",
                [(run_id, name, value) for name, value in metrics.items()],
            )
    return run_id
