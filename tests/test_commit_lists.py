"""Bisect commit lists (D98): stored by `perfhound pull` from the summary next to the runs."""

import json

import pytest

from perfhound import db
from perfhound.store import store_commit_lists


def _summary(path, commits, searched):
    path.write_text(json.dumps({"good": commits[0], "bad": commits[-1], "commits": searched,
                                "tested": [], "culprits": [], "commit_list": commits,
                                "metric": "ttft_mean_ms", "load": 4.0}))


def test_pull_stores_the_list_found_next_to_the_run_folder(conn, tmp_path):
    (tmp_path / "bisect-x").mkdir()
    _summary(tmp_path / "bisect-x-bisect.json", ["a", "b", "c"], 3)
    assert store_commit_lists(tmp_path / "bisect-x", conn) == ["bisect-x"]
    assert db.load_bisect_commits(conn, "bisect-x") == ["a", "b", "c"]
    (info,) = conn.execute("SELECT info FROM experiments WHERE name = 'bisect-x'").fetchone()
    assert info == {"bisect_metric": "ttft_mean_ms", "bisect_load": 4.0}
    # Storing again replaces rather than doubling.
    _summary(tmp_path / "bisect-x-bisect.json", ["a", "b", "c", "d"], 4)
    store_commit_lists(tmp_path / "bisect-x", conn)
    assert db.load_bisect_commits(conn, "bisect-x") == ["a", "b", "c", "d"]


def test_a_list_that_does_not_match_the_search_is_refused(conn, tmp_path):
    (tmp_path / "bisect-y").mkdir()
    _summary(tmp_path / "bisect-y-bisect.json", ["a", "b"], 3)
    with pytest.raises(ValueError, match="searched 3"):
        store_commit_lists(tmp_path / "bisect-y", conn)
