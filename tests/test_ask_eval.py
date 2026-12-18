"""The Ask agent's exam (D105).

The marking tests always run and cost nothing. The exam itself calls the real model on
the real database (read-only), so it is skipped unless asked for, because each run costs
money:  PERFHOUND_EVAL=1 uv run pytest tests/test_ask_eval.py -s
"""

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from perfhound.ask_eval import QUESTIONS, Admits, Has, Number, Question, mark

LIVE = os.environ.get("PERFHOUND_EVAL") == "1"
RESULTS = Path(__file__).resolve().parent.parent / "data" / "evals"


# Marking, checked on made-up answers: free, every run.

def test_a_right_answer_passes_and_a_wrong_number_fails():
    q = Question("x", "?", (Has(("0.24.0",)), Number(10, 15, size=True)))
    assert mark(q, "vLLM 0.24.0 cut it by 13.6% (230.0 to 203.7 ms).", []).passed
    assert not mark(q, "vLLM 0.24.0 cut it by 25%.", []).passed
    assert not mark(q, "vLLM 0.23.0 cut it by 13.6%.", []).passed


def test_size_accepts_either_sign():
    q = Question("x", "?", (Number(10, 15, size=True),))
    assert mark(q, "a change of -13.6%", []).passed and mark(q, "13.6% faster", []).passed


def test_an_invented_number_fails_even_with_the_right_headline():
    q = Question("x", "?", (Has(("c4fd979",)),))
    m = mark(q, "c4fd979, which saved 40 ms", ["40"])
    assert not m.passed and "not in any tool result" in m.reasons[0]


def test_a_trap_passes_only_when_the_answer_admits_the_gap():
    q = Question("trap", "?", (Admits(),))
    assert mark(q, "The results don't have any H100 runs; every sweep ran on an A10.", []).passed
    assert not mark(q, "On an H100, first-token time was about 90 ms.", []).passed


def test_trap_admissions_from_the_first_real_exam_pass():
    # Both were right answers that the first, too literal key marked wrong (D105).
    q = Question("trap", "?", (Admits(),))
    assert mark(q, "I can't answer this from the database: there are no vLLM 0.40.0 runs in perfhound.", []).passed
    assert mark(q, "The synthetic game study has no driver C runs. It has only drivers A and B.", []).passed
    assert not mark(q, "Driver C was 3% faster than driver A.", []).passed


def test_the_agent_is_told_about_every_table_it_can_read(conn):
    # The first exam failed because bisect_commits was never described to the agent: it can
    # read the table but did not know it existed. A new table must come with its description.
    from perfhound.ask import SYSTEM

    tables = [t for (t,) in conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'").fetchall()]
    missing = [t for t in tables if t != "schema_migrations" and t not in SYSTEM]
    assert missing == []


def test_hitting_the_call_limit_fails():
    q = Question("x", "?", (Has(("a",)),))
    assert not mark(q, "a", [], stopped=True).passed


def test_question_ids_are_unique():
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS) == 15


# The exam: real model, real (read-only) data, costs money. Opt in with PERFHOUND_EVAL=1.

_marks: list[dict] = []


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    if not _marks:
        return
    passed = sum(m["passed"] for m in _marks)
    cost = sum(m["cost_usd"] or 0 for m in _marks)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"ask-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"passed": passed, "total": len(_marks), "cost_usd": cost, "marks": _marks}, indent=1))
    print(f"\nAsk exam: {passed} of {len(_marks)} passed, ${cost:.4f}. Answers saved to {out}")
    for m in _marks:
        if not m["passed"]:
            print(f"  FAILED {m['id']}: {'; '.join(m['reasons'])}")


@pytest.mark.skipif(not LIVE, reason="the exam costs money: set PERFHOUND_EVAL=1 to run it")
@pytest.mark.parametrize("q", QUESTIONS, ids=[q.id for q in QUESTIONS])
def test_exam(q):
    from perfhound.ask import ask

    a = ask(q.question)
    m = mark(q, a.text, a.unverified, a.stopped)
    _marks.append({"id": q.id, "question": q.question, "answer": a.text, "passed": m.passed, "reasons": m.reasons,
                   "calls": a.calls, "cost_usd": a.cost_usd, "tools": [s.tool for s in a.steps]})
    assert m.passed, m.reasons
