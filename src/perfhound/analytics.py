"""The tools behind `perfhound ask`, and the check on its answers. No model calls here.

Three tools (D85), all running as perfhound_reader, a database user that may only read
(D86, migration 005):
  run_sql  one read-only query; stops after TIMEOUT_S seconds; at most MAX_ROWS rows back
  compare  two lists of run ids and a metric: the Welch test from compare.py
  report   the existing `perfhound report` for one experiment

Every tool returns text: what the model reads is exactly what the number check reads.

The number check (D87): every number in the model's reply must appear in a tool result
or in the question. Rounding is allowed (10.876 may be written 10.9) and so is a dropped
minus sign (-10.9% may be written "10.9% faster"). Versions such as 0.24.0 must match
exactly. A number worked out in the model's head fails: it must come from a tool.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime

import psycopg

from perfhound import db
from perfhound.compare import compare, verdict
from perfhound.report import report

READER = "perfhound_reader"
TIMEOUT_S = 5
MAX_ROWS = 200
MAX_CELL = 200  # characters per cell: a row of game frames holds thousands of numbers


def reader_connect(timeout_s: float = TIMEOUT_S) -> psycopg.Connection:
    """A connection as the read-only user, with a time limit on every query."""
    options = f"-c statement_timeout={int(timeout_s * 1000)} -c default_transaction_read_only=on"
    return psycopg.connect(db.dsn(), user=READER, options=options, autocommit=True)


@dataclass
class ToolResult:
    text: str
    is_error: bool = False


# ------------------------------------------------------------------ run_sql

def run_sql(conn: psycopg.Connection, sql: str) -> ToolResult:
    sql = sql.strip().rstrip(";").strip()
    if ";" in sql:
        return ToolResult("one statement at a time, please", is_error=True)
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            if cur.description is None:
                return ToolResult("the statement returned no rows")
            columns = [c.name for c in cur.description]
            rows = cur.fetchmany(MAX_ROWS + 1)
    except psycopg.Error as e:
        return ToolResult(f"{type(e).__name__}: {str(e).strip()}", is_error=True)

    lines = [" | ".join(columns)]
    lines += [" | ".join(_cell(v) for v in row) for row in rows[:MAX_ROWS]]
    if len(rows) > MAX_ROWS:
        lines.append(f"(stopped at {MAX_ROWS} rows: aggregate, filter or add LIMIT)")
    else:
        lines.append(f"({len(rows)} rows)")
    return ToolResult("\n".join(lines))


def _cell(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        text = f"{value:.6g}"
    elif isinstance(value, (datetime, date)):
        text = value.isoformat()
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, default=str)
    else:
        text = str(value)
    if len(text) > MAX_CELL:
        size = f" ({len(value)} values)" if isinstance(value, list) else ""
        text = text[:MAX_CELL] + f"...{size}"
    return text


# ------------------------------------------------------------------ compare

def compare_tool(conn: psycopg.Connection, a_ids: list[int], b_ids: list[int], metric: str) -> ToolResult:
    def values(ids):
        rows = conn.execute(
            "SELECT run_id, value FROM run_metrics WHERE run_id = ANY(%s) AND name = %s", (list(ids), metric)
        ).fetchall()
        return {r: v for r, v in rows}

    a, b = values(a_ids), values(b_ids)
    missing = sorted(set(a_ids) - set(a) | set(b_ids) - set(b))
    if len(a) < 2 or len(b) < 2:
        return ToolResult(f"need at least 2 runs with {metric} on each side; found {len(a)} and {len(b)}",
                          is_error=True)
    c = compare(list(a.values()), list(b.values()))
    lines = [
        f"metric {metric}: A {c.n_a} runs, average {c.mean_a:.6g}; B {c.n_b} runs, average {c.mean_b:.6g}",
        f"change B vs A {c.change_pct:+.2f}%, 95% range {c.low_pct:+.2f}% to {c.high_pct:+.2f}%",
        f"verdict: {verdict(metric, c)}",
    ]
    if missing:
        lines.append(f"runs without {metric} (left out): {missing}")
    return ToolResult("\n".join(lines))


# ------------------------------------------------------------------ report

def report_tool(conn: psycopg.Connection, experiment: str, metric: str | None = None) -> ToolResult:
    try:
        return ToolResult(report(conn, experiment, None, metric))
    except (ValueError, psycopg.Error) as e:
        return ToolResult(str(e), is_error=True)


# ------------------------------------------------------------------ number check

# A number not glued to a word (so "c4fd979" holds none) and not a date's "-12".
# 1,845 is one number; 0.24.0 is a version, kept as text.
_NUMBER = re.compile(r"(?<![\w.,@-])(-?)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)*)")
_VERSION_INSIDE = re.compile(r"\d+(?:\.\d+){2,}")


@dataclass(frozen=True)
class Num:
    text: str  # as written, e.g. "10.9" or "0.24.0"
    value: float | None  # None for a version
    decimals: int


def numbers_in(text: str) -> list[Num]:
    out = [Num(v, None, 0) for v in _VERSION_INSIDE.findall(text)]  # also inside "vllm@0.24.0"
    for sign, body in _NUMBER.findall(text):
        if body.count(".") >= 2:
            continue  # a version, counted above
        plain = body.replace(",", "")
        decimals = len(plain.split(".")[1]) if "." in plain else 0
        out.append(Num(sign + body, float(sign + plain), decimals))
    return out


def number_spans(text: str) -> list[tuple[int, int, str]]:
    """Where each number that numbers_in() checks sits in the text: (start, end, as written).
    For the dashboard, to highlight each number by whether it passed the check."""
    spans = [(m.start(), m.end(), m.group()) for m in _VERSION_INSIDE.finditer(text)]
    taken = [(a, b) for a, b, _ in spans]
    for m in _NUMBER.finditer(text):
        if m.group(2).count(".") >= 2 or any(a <= m.start() < b for a, b in taken):
            continue  # a version, already in the list
        spans.append((m.start(), m.end(), m.group()))
    return sorted(spans)


def unverified(reply: str, sources: list[str]) -> list[str]:
    """Numbers in the reply that appear in none of the sources (tool results and question)."""
    known = [n for s in sources for n in numbers_in(s)]
    versions = {n.text for n in known if n.value is None}
    values = [abs(n.value) for n in known if n.value is not None]
    values += [float(".".join(v.split(".")[:2])) for v in versions]  # "0.24" short for 0.24.0
    bad = []
    for n in numbers_in(reply):
        if n.value is None:
            ok = n.text in versions
        else:
            half_step = 0.5 * 10 ** -n.decimals  # "10.9" covers 10.85 to 10.95
            ok = any(abs(v - abs(n.value)) <= half_step + 1e-9 for v in values)
        if not ok and n.text not in bad:
            bad.append(n.text)
    return bad


def mark(reply: str, bad: list[str]) -> str:
    for text in bad:
        reply = re.sub(rf"(?<![\w.]){re.escape(text)}(?![\d])", f"{text} [not in results]", reply)
    return reply
