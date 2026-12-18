"""The ask loop (D83 to D89) driven by a scripted fake Haiku: no API calls, nothing spent."""

import subprocess
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from perfhound import ask as ask_mod
from perfhound import db
from perfhound.analytics import reader_connect
from perfhound.ask import MAX_CALLS, api_key, ask, format_answer


def tool(name, **inputs):
    return SimpleNamespace(type="tool_use", id=f"call-{name}", name=name, input=inputs)


def text(t):
    return SimpleNamespace(type="text", text=t)


class FakeHaiku:
    """Plays back a script: each entry is the content of one reply (a list of blocks)."""

    def __init__(self, script):
        self.script = list(script)
        self.sent = []  # the messages it was sent, call by call
        self.messages = self

    def create(self, **kwargs):
        self.sent.append([dict(m) for m in kwargs["messages"]])
        content = self.script.pop(0) if self.script else [tool("run_sql", sql="SELECT 1")]
        return SimpleNamespace(content=content, usage=SimpleNamespace(
            input_tokens=1_000, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0))


@pytest.fixture()
def two_versions(conn):
    machine = db.upsert_machine(conn, {"cpu": "test"})
    exp = db.get_or_create_experiment(conn, "ask-test", "sweep")
    now = datetime.now(timezone.utc)
    ids = {}
    for subject, values in (("vllm@0.23.0", [267.0, 268.5, 266.2, 267.8]), ("vllm@0.24.0", [238.1, 239.0, 237.5, 238.6])):
        ids[subject] = [db.save_inference_run(
            conn, db.RunRecord(exp, machine, "inference", subject, {"concurrency": 4.0}, {}, i, now, now, 1.0),
            [], {"ttft_mean_ms": v}) for i, v in enumerate(values)]
    conn.commit()
    r = reader_connect()
    yield ids, r
    r.close()


QUESTION = "Is 0.24.0 faster than 0.23.0 at first token, 4 users?"


def find_then_compare(ids):
    return [
        [tool("run_sql", sql="SELECT id, subject FROM runs ORDER BY id")],
        [tool("compare", a_run_ids=ids["vllm@0.23.0"], b_run_ids=ids["vllm@0.24.0"], metric="ttft_mean_ms")],
    ]


def test_a_checked_answer_comes_back_with_its_steps(two_versions):
    ids, reader = two_versions
    reply = "Yes: at 4 users 0.24.0 cut ttft_mean_ms from 267.4 to 238.3 ms, 10.9% faster, and the change is real."
    fake = FakeHaiku(find_then_compare(ids) + [[text(reply)]])
    a = ask(QUESTION, fake, reader)
    assert a.text == reply and a.unverified == [] and a.calls == 3
    assert [s.tool for s in a.steps] == ["run_sql", "compare"]
    assert "REAL: better" in a.steps[1].result
    assert "--- step 1: run_sql" in format_answer(a)


def test_a_made_up_number_is_sent_back_once_and_fixed(two_versions):
    ids, reader = two_versions
    fake = FakeHaiku(find_then_compare(ids) + [
        [text("0.24.0 is about 29 ms faster.")],  # 267.4 - 238.3, done in its head
        [text("0.24.0 is 10.9% faster at 4 users (267.4 to 238.3 ms).")],
    ])
    a = ask(QUESTION, fake, reader)
    assert a.unverified == [] and a.text.startswith("0.24.0 is 10.9% faster")
    told = fake.sent[3][-1]["content"]
    assert "not in any tool result: 29" in told


def test_a_number_still_wrong_after_the_retry_is_marked(two_versions):
    ids, reader = two_versions
    fake = FakeHaiku(find_then_compare(ids) + [[text("About 29 ms faster.")], [text("About 29 ms faster.")]])
    a = ask(QUESTION, fake, reader)
    assert a.unverified == ["29"] and "29 [not in results]" in a.text


def test_a_runaway_loop_stops_at_the_limit(two_versions):
    _, reader = two_versions
    fake = FakeHaiku([])  # asks for a tool forever
    a = ask(QUESTION, fake, reader)
    assert a.stopped and a.calls == MAX_CALLS and len(fake.sent) == MAX_CALLS


def test_tool_mistakes_go_back_to_the_model_as_errors(two_versions):
    _, reader = two_versions
    fake = FakeHaiku([[tool("drop_everything")], [tool("compare", metric="ttft_mean_ms")],
                      [tool("run_sql", sql="DELETE FROM runs")], [text("I could not do that.")]])
    a = ask(QUESTION, fake, reader)
    assert [s.is_error for s in a.steps] == [True, True, True]
    assert "cannot execute DELETE" in a.steps[2].result  # refused by Postgres


def test_cost_uses_the_price_list(monkeypatch):
    monkeypatch.setitem(ask_mod.PRICES, ask_mod.MODEL, (1.0, 5.0))
    a = ask_mod.Answer("q", "", tokens={"input": 20_000, "output": 2_000, "cache_read": 0, "cache_write": 0})
    assert a.cost_usd == pytest.approx(0.03)


# ------------------------------------------------------------------ the key (D89)

def _repo(tmp_path, ignore: bool):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    if ignore:
        (tmp_path / ".gitignore").write_text(".env\n")
    (tmp_path / ".env").write_text("# comment\nANTHROPIC_API_KEY=sk-test-123\n")
    return tmp_path


def test_key_from_an_ignored_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert api_key(_repo(tmp_path, ignore=True)) == "sk-test-123"


def test_env_file_not_ignored_by_git_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not ignored by git"):
        api_key(_repo(tmp_path, ignore=False))


def test_environment_variable_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    assert api_key(_repo(tmp_path, ignore=True)) == "sk-from-env"
