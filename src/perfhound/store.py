"""Where runs get saved.

Two stores with the same three methods, so the benchmark code doesn't care which it has:

  PostgresStore  straight into the database (on the Mac).
  FileStore      one JSON file per run, written the moment the run ends (on a Modal GPU,
                 into Modal storage). Nothing is lost if the laptop is off or the study dies
                 halfway: every finished run is already a file.

`pull()` later reads those files into Postgres with the same save code the Mac uses.
Each file carries a unique id, stored in the run's env as remote_id, so pulling the
same folder twice imports nothing the second time. A unique index on remote_id
(migration 002) makes Postgres enforce that, even if two pulls run at once.

Each file also says which file format it uses (FORMAT). If the format ever changes,
bump it, and pull refuses files newer than it understands instead of misreading them.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from perfhound import db
from perfhound.harness.client import RequestResult

FORMAT = 1  # version of the run-file layout; see the module docstring


class PostgresStore:
    def __init__(self, conn):
        self.conn = conn

    def machine(self, info: dict) -> int:
        return db.upsert_machine(self.conn, info)

    def experiment(self, name: str, kind: str) -> int:
        return db.get_or_create_experiment(self.conn, name, kind)

    def save_run(self, run: db.RunRecord, requests, metrics: dict) -> int:
        return db.save_inference_run(self.conn, run, requests, metrics)


class FileStore:
    """Writes each run to <directory>/<id>.json. Ids handed out are local to this store."""

    def __init__(self, directory: str | Path, after_save=None):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.after_save = after_save  # e.g. a Modal volume commit, so the file survives a crash
        self._machines: list[dict] = []
        self._experiments: list[dict] = []
        self._saved = 0

    def machine(self, info: dict) -> int:
        self._machines.append(info)
        return len(self._machines) - 1

    def experiment(self, name: str, kind: str) -> int:
        self._experiments.append({"name": name, "kind": kind})
        return len(self._experiments) - 1

    def save_run(self, run: db.RunRecord, requests, metrics: dict) -> int:
        record = asdict(run)
        machine = self._machines[record.pop("machine_id")]
        experiment = self._experiments[record.pop("experiment_id")]
        remote_id = uuid.uuid4().hex
        doc = {
            "format": FORMAT,
            "remote_id": remote_id,
            "machine": machine,
            "experiment": experiment,
            "run": record,
            "requests": [_request_dict(r) for r in requests],
            "metrics": metrics,
        }
        path = self.dir / f"{run.started_at:%Y%m%dT%H%M%S%f}-{remote_id[:8]}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, default=_json_default))
        os.replace(tmp, path)  # a half-written file never looks like a finished run
        if self.after_save:
            self.after_save()
        self._saved += 1
        return self._saved


def _request_dict(r) -> dict:
    d = asdict(r)
    d.pop("start_ns", None)  # clock readings local to the GPU machine; not stored in Postgres either
    d.pop("end_ns", None)
    return d


def _json_default(obj):
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"can't store {type(obj).__name__} as JSON")


def bisect_summaries(directory: str | Path) -> list[Path]:
    """A bisect's summary sits next to its run folder (bisect-fix-v1/ and
    bisect-fix-v1-bisect.json), or inside a folder being pulled."""
    directory = Path(directory)
    sibling = directory.with_name(directory.name + "-bisect.json")
    return sorted({*directory.rglob("*-bisect.json"), *([sibling] if sibling.exists() else [])})


def store_commit_lists(directory: str | Path, conn) -> list[str]:
    """Store the commit list of every bisect summary found that has one (D98).
    Returns the experiments stored. Summaries without a list: see `perfhound fill-commits`."""
    stored = []
    for path in bisect_summaries(directory):
        doc = json.loads(path.read_text())
        commits = doc.get("commit_list")
        if not commits:
            continue
        if len(commits) != doc["commits"]:
            raise ValueError(f"{path}: commit_list has {len(commits)} commits, the bisect searched {doc['commits']}")
        name = path.name.removesuffix("-bisect.json")
        exp = db.get_or_create_experiment(conn, name, "bisect")
        db.save_bisect_commits(conn, exp, commits)
        # The measure and load that judged it: older bisects only wrote these in the summary.
        conn.execute("UPDATE experiments SET info = info || %s WHERE id = %s",
                     (Jsonb({"bisect_metric": doc["metric"], "bisect_load": doc["load"]}), exp))
        conn.commit()
        stored.append(name)
    return stored


def pull(directory: str | Path, conn) -> tuple[int, int]:
    """Import every run file in `directory` (searched recursively) into Postgres.

    Returns (imported, skipped). Skipped = already imported earlier.
    """
    files = sorted(Path(directory).rglob("*.json"))
    imported = skipped = 0
    store = PostgresStore(conn)
    for path in files:
        doc = json.loads(path.read_text())
        if not (isinstance(doc, dict) and "remote_id" in doc and "run" in doc):
            continue  # not a perfhound run file (e.g. AIPerf's exports sitting nearby)
        if doc.get("format", 1) > FORMAT:
            raise ValueError(f"{path} uses file format {doc['format']}; this perfhound reads up to "
                             f"{FORMAT}. Update perfhound before pulling.")
        exists = conn.execute(
            "SELECT 1 FROM runs WHERE env->>'remote_id' = %s", (doc["remote_id"],)
        ).fetchone()
        if exists:
            skipped += 1
            continue
        r = doc["run"]
        run = db.RunRecord(
            experiment_id=store.experiment(doc["experiment"]["name"], doc["experiment"]["kind"]),
            machine_id=store.machine(doc["machine"]),
            workload=r["workload"],
            subject=r["subject"],
            config=r["config"],
            env=r["env"] | {"remote_id": doc["remote_id"]},
            repeat_idx=r["repeat_idx"],
            started_at=datetime.fromisoformat(r["started_at"]),
            finished_at=datetime.fromisoformat(r["finished_at"]),
            wall_s=r["wall_s"],
        )
        requests = [_request_from_dict(q) for q in doc["requests"]]
        try:
            store.save_run(run, requests, doc["metrics"])
        except psycopg.errors.UniqueViolation:
            # Another pull imported this file between our check and our save.
            # save_inference_run's transaction already rolled back, so nothing is half-saved.
            skipped += 1
            continue
        imported += 1
    return imported, skipped


_REQUEST_FIELDS = {f.name for f in fields(RequestResult)}


def _request_from_dict(q: dict) -> RequestResult:
    """Tolerate files from older perfhound versions: a field that no longer exists is
    ignored, and a field added since gets its default."""
    return RequestResult(**{k: v for k, v in q.items() if k in _REQUEST_FIELDS})
