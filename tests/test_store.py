"""Runs saved as files (as on a Modal GPU), then pulled into Postgres."""

import asyncio
import json

from aiohttp import web

from perfhound.bench import Plan, execute
from perfhound.store import FileStore, pull


def _run_to_files(directory):
    from perfhound.mockserver import build_app

    commits = []

    async def go():
        runner = web.AppRunner(build_app(5, 1))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            plan = Plan(base_url=url, experiment="files-test", load_points=(1, 2), repeats=2,
                        requests=8, warmup=1, output_tokens=8,
                        allow_busy=True, allow_battery=True, allow_low_power=True)
            store = FileStore(directory, after_save=lambda: commits.append(1))
            return await execute(plan, log=lambda *_: None, store=store)
        finally:
            await runner.cleanup()

    asyncio.run(go())
    return commits


def test_each_run_is_a_file_the_moment_it_ends(tmp_path):
    commits = _run_to_files(tmp_path)
    files = sorted(tmp_path.glob("*.json"))
    assert len(files) == 4 == len(commits)  # one file and one commit per run
    assert not list(tmp_path.glob("*.tmp"))  # no half-written leftovers
    doc = json.loads(files[0].read_text())
    assert doc["experiment"] == {"name": "files-test", "kind": "sweep"}
    assert len(doc["requests"]) == 9  # 1 warmup + 8 measured
    assert "output_tok_s" in doc["metrics"]


def test_pull_imports_once(tmp_path, conn):
    _run_to_files(tmp_path)
    assert pull(tmp_path, conn) == (4, 0)
    assert pull(tmp_path, conn) == (0, 4)  # pulling again imports nothing new

    runs = conn.execute(
        "SELECT count(*), count(DISTINCT env->>'remote_id') FROM runs r"
        " JOIN experiments e ON e.id = r.experiment_id WHERE e.name = 'files-test'"
    ).fetchone()
    assert runs == (4, 4)
    n_requests = conn.execute("SELECT count(*) FROM inference_requests").fetchone()[0]
    assert n_requests == 4 * 9
    # The analysis code sees pulled runs exactly like local ones.
    from perfhound.compare import Selector, load_runs

    assert len(load_runs(conn, Selector.parse("files-test@2"))) == 2


def test_database_refuses_a_second_copy_even_if_the_check_is_skipped(tmp_path, conn, monkeypatch):
    # Simulate two pulls racing: both pass the "already have it?" check before either saves.
    _run_to_files(tmp_path)
    assert pull(tmp_path, conn) == (4, 0)
    real_execute = conn.execute

    def check_always_says_new(query, *args, **kwargs):
        if "env->>'remote_id' = %s" in query:
            return real_execute("SELECT 1 WHERE false")
        return real_execute(query, *args, **kwargs)

    monkeypatch.setattr(conn, "execute", check_always_says_new)
    assert pull(tmp_path, conn) == (0, 4)  # the unique index caught all four
    monkeypatch.undo()
    assert conn.execute("SELECT count(*) FROM runs").fetchone()[0] == 4


def test_old_files_still_import(tmp_path, conn):
    _run_to_files(tmp_path)
    path = sorted(tmp_path.glob("*.json"))[0]
    doc = json.loads(path.read_text())
    del doc["format"]  # written before formats existed
    for q in doc["requests"]:
        q["field_that_was_removed_later"] = 1  # unknown field: ignored
        del q["send_lag_ms"]  # field added later: gets its default
    path.write_text(json.dumps(doc))
    assert pull(tmp_path, conn) == (4, 0)


def test_files_from_a_newer_perfhound_are_refused(tmp_path, conn):
    import pytest

    _run_to_files(tmp_path)
    path = sorted(tmp_path.glob("*.json"))[0]
    doc = json.loads(path.read_text())
    doc["format"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="file format 99"):
        pull(tmp_path, conn)


def test_other_json_files_are_ignored(tmp_path, conn):
    (tmp_path / "profile_export_aiperf.json").write_text('{"request_latency": {"unit": "ms"}}')
    (tmp_path / "list.json").write_text("[1, 2]")
    assert pull(tmp_path, conn) == (0, 0)


def test_each_run_records_gpu_temperature_when_there_is_a_gpu(tmp_path, monkeypatch):
    from perfhound import bench

    readings = iter([(40.0, 1700.0), (44.0, 1695.0)] * 10)
    monkeypatch.setattr(bench, "_gpu_temp_clock", lambda: next(readings))
    monkeypatch.setattr(bench, "ensure_quiet", lambda *a, **k: None)
    _run_to_files(tmp_path)
    env = json.loads(sorted(tmp_path.glob("*.json"))[0].read_text())["run"]["env"]
    assert env["gpu_start"] == {"temp_c": 40.0, "clock_mhz": 1700.0}
    assert env["gpu_end"] == {"temp_c": 44.0, "clock_mhz": 1695.0}


def test_no_gpu_means_no_gpu_fields(tmp_path):
    _run_to_files(tmp_path)  # the Mac: nvidia-smi doesn't exist
    env = json.loads(sorted(tmp_path.glob("*.json"))[0].read_text())["run"]["env"]
    assert "gpu_start" not in env
