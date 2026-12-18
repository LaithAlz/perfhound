"""perfhound's JSON API (D92): the dashboard is one client of it; a script or a CI job can be another.

  GET  /api/experiments          every study: name, kind, run count, dates, GPUs
  GET  /api/findings             every change point in every sweep, for every measure and
                                 load, plus the series where nothing changed (D97)
  GET  /api/sweeps/{name}        one sweep or A/B: each version's runs per load, neighbour
                                 comparisons, and change points (the vLLM history page)
  GET  /api/bisects/{name}       one bisect: each commit tested, its label and position in the
                                 range, the window of suspects after each step, the culprit
  GET  /api/games/{name}         one game study: each setup's captures and comparisons
  GET  /api/captures/{run_id}    one capture's raw frame times, where auto-trim cut, and its
                                 stutters (the frame-time trace)
  POST /api/ask                  {"question": ...}: the Haiku agent (costs a fraction of a cent)

Every request reads through the read-only database user (D86), so the API cannot change
the data whatever it is asked. `perfhound serve` listens on this machine only
(127.0.0.1): /api/ask spends money, so it is not offered to the network.

The numbers come from the same code as the command line reports (report.py, compare.py,
changepoint.py), so the dashboard and `perfhound report` can never disagree.
"""

from __future__ import annotations

import math
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from perfhound import analytics, db
from perfhound.bisect import narrowing
from perfhound.changepoint import benjamini_hochberg, search
from perfhound.compare import HIGHER_IS_BETTER, Comparison, verdict
from perfhound.frames import stutters
from perfhound.noise import t_multiplier
from perfhound.report import TURNS_METRICS, bisect_report, game_report, load_experiment, turns_report


class Question(BaseModel):
    # Module level, not inside create_app: with postponed annotations FastAPI resolves the
    # type by name, and a class local to the function would be taken for a query string.
    question: str


def create_app(connect=analytics.reader_connect, ask_fn=None) -> FastAPI:
    """connect opens a read-only connection; ask_fn answers a question (tests pass fakes)."""
    app = FastAPI(title="perfhound", version="0.1")

    def study(name: str, kinds: tuple[str, ...]):
        with connect() as conn:
            try:
                kind, runs = load_experiment(conn, name)
            except ValueError as e:
                raise HTTPException(404, str(e)) from e
        if kind not in kinds:
            raise HTTPException(400, f"{name} is a {kind!r} study, not {' or '.join(kinds)}")
        return runs

    @app.get("/api/experiments")
    def experiments():
        with connect() as conn:
            rows = conn.execute(
                """
                SELECT e.name, e.kind, count(r.id), min(r.started_at), max(r.finished_at),
                       array_remove(array_agg(DISTINCT COALESCE(m.info->'gpus'->0->>'name', m.info->>'gpu')), NULL)
                FROM experiments e
                JOIN runs r ON r.experiment_id = e.id
                JOIN machines m ON m.id = r.machine_id
                GROUP BY e.id ORDER BY min(r.started_at)
                """
            ).fetchall()
        return [{"name": n, "kind": k, "runs": c, "first_run": a, "last_run": b, "gpus": g}
                for n, k, c, a, b, g in rows]

    @app.get("/api/sweeps/{name}")
    def sweep(name: str, metric: str = "ttft_mean_ms"):
        try:
            return _sweep(name, study(name, ("sweep", "ab")), metric)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/findings")
    def findings():
        """The page a performance engineer opens first (D97): everything that changed, across
        every sweep, measure and load, sorted lasting changes first and then by size."""
        with connect() as conn:
            names = [n for (n,) in conn.execute(
                "SELECT name FROM experiments WHERE kind = 'sweep' ORDER BY id").fetchall()]
            studies = {n: load_experiment(conn, n)[1] for n in names}
        rows, steady, tested = [], [], []
        for name, runs in studies.items():
            for metric in FINDING_METRICS:
                try:
                    body = _sweep(name, runs, metric)
                except ValueError:
                    continue  # this sweep did not record this measure
                for load in body["loads"]:
                    if not any(a["values"] for a in load["arms"]):
                        continue
                    where = {"experiment": name, "metric": metric, "load": load["load"], "gpus": body["gpus"],
                             "versions": len(load["arms"]), "runs": sum(a["n"] for a in load["arms"])}
                    tested += load["tested_p_values"]
                    if not load["change_points"]:
                        steady.append(where)
                    steps = {(c["a"], c["b"]): c for c in load["neighbours"] if c}
                    for cp in load["change_points"]:
                        went_up = cp["change_pct"] > 0
                        rows.append({**where, **cp, "better": went_up == (metric in HIGHER_IS_BETTER),
                                     "step": steps.get((cp["after_arm"], cp["arm"]))})
        # Correct for testing many series (D104). Every found change point is one of the tested
        # splits, so its q-value comes from ranking its p-value among all of them.
        q = benjamini_hochberg(tested) if tested else []
        q_of = {}
        for p, qv in zip(tested, q):
            q_of[p] = min(q_of.get(p, 1.0), qv)  # equal p-values get equal q-values
        for r in rows:
            r["q_value"] = q_of[r["p_value"]]
            r["tiny"] = abs(r["change_pct"]) < MATTERS_PCT
        rows.sort(key=lambda r: (r["inside_a_version"], -abs(r["change_pct"])))
        correction = {"tests": len(tested), "findings": len(rows),
                      "pass_at_5pct": sum(r["q_value"] < 0.05 for r in rows),
                      "largest_q": max((r["q_value"] for r in rows), default=None)}
        return {"findings": rows, "steady": steady, "correction": correction, "matters_pct": MATTERS_PCT}

    @app.get("/api/bisects/{name}")
    def bisect(name: str, metric: str | None = None):
        runs = study(name, ("bisect",))
        with connect() as conn:
            commits = db.load_bisect_commits(conn, name)
            (info,) = conn.execute("SELECT info FROM experiments WHERE name = %s", (name,)).fetchone()
        try:
            rep = bisect_report(runs, metric or info.get("bisect_metric"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        where = {c: i for i, c in enumerate(commits)}
        steps = 0
        tested = []
        for t in rep.tested:
            steps += t.role == "step"
            tested.append({
                "step": steps if t.role == "step" else None, "commit": t.commit, "role": t.role,
                "position": where.get(t.commit),
                "label": t.label, "runs": len(t.values), "mean": _mean(t.values), "values": t.values,
                "ready_s": t.start.metrics.get("ready_s") if t.start else None,
            })
        return {
            "experiment": name, "metric": rep.metric, "load": rep.load, "gpus": sorted(rep.gpus),
            "tested": tested, "culprit": rep.culprit, "steps": steps, "confirm_load": rep.confirm_load,
            # The searched range (D98): empty for a bisect whose commit list was never stored.
            "commits": len(commits), "good": commits[0] if commits else None, "bad": commits[-1] if commits else None,
            "culprit_position": where.get(rep.culprit),
            "narrowing": narrowing(commits, [(t.commit, t.label if t.label in ("old", "new") else "skip")
                                             for t in rep.tested if t.role == "step"]) if commits else [],
            "confirm": [_comparison("before", "culprit", c, m) for m, c in rep.confirm],
        }

    @app.get("/api/games/{name}")
    def games(name: str, metric: str | None = None):
        runs = study(name, ("game",))
        rep = game_report(runs, None) if metric is None else game_report(runs, None, (metric,))
        with connect() as conn:
            (info,) = conn.execute("SELECT info FROM experiments WHERE name = %s", (name,)).fetchone()
        return {
            "experiment": name,
            # Generated captures with a known answer (D101): the page shows a badge and the key.
            "synthetic": bool(info.get("synthetic")), "answer_key": info.get("answer_key"), "source": info.get("source"),
            "metrics": list(rep.metrics),
            "setups": [{"setup": s, "gpu": rep.gpus[s], "captures": [_capture(r) for r in rep.captures[s]]}
                       for s in rep.setups],
            "versus_first": [{"setup": s, "comparisons": [_comparison(rep.setups[0], s, c, m) for m, c in results]}
                             for s, results in rep.versus_first],
            "unsettled": rep.unsettled,
        }

    @app.get("/api/captures/{run_id}")
    def capture(run_id: int):
        """Every frame of one capture, including the loading and warm-up auto-trim cut (D81),
        so the trace can show what was left out. Stutters are found on the gameplay only,
        as in the stored metrics, and returned as positions in the whole capture."""
        with connect() as conn:
            try:
                frame_ms, display_ms, dropped = db.load_game_frames(conn, run_id)
            except KeyError as e:
                raise HTTPException(404, str(e)) from e
            row = conn.execute("SELECT env, subject FROM runs WHERE id = %s", (run_id,)).fetchone()
        env, subject = row
        start = env.get("trim_start_frame", 0)  # captures stored before auto-trim kept every frame
        return {
            "run_id": run_id, "subject": subject, "source_file": env.get("source_file"),
            "frame_ms": frame_ms, "dropped": dropped,
            # A frame never shown is NaN in the database; JSON has no NaN, so it goes as null.
            "display_ms": None if display_ms is None else [None if math.isnan(v) else v for v in display_ms],
            "trim_start_frame": start, "trim_settled": env.get("trim_settled"),
            "stutters": [int(i) + start for i in stutters(frame_ms[start:])],
        }

    @app.post("/api/ask")
    def ask_endpoint(q: Question):
        from perfhound.ask import ask

        answer = (ask_fn or ask)(q.question)
        return {
            "text": answer.text, "steps": [asdict(s) for s in answer.steps], "unverified": answer.unverified,
            # Every number the check looked at, and whether a tool result backs it (D83).
            "numbers": [{"start": a, "end": b, "text": t, "verified": t not in answer.unverified}
                        for a, b, t in analytics.number_spans(answer.text)],
            "stopped": answer.stopped, "calls": answer.calls, "tokens": answer.tokens, "cost_usd": answer.cost_usd,
        }

    return app


# The measures the findings page looks across: time to first token, time per token, throughput.
# The smallest change worth acting on (D106). Statistics says whether a change is real; this
# says whether it matters. A judgement, not a measurement: under 1% is below what a user
# would notice and too small to justify a bisect. Smaller real changes stay listed, apart.
MATTERS_PCT = 1.0

FINDING_METRICS = ("ttft_mean_ms", "tpot_mean_ms", "output_tok_s")


def _sweep(name: str, runs, metric: str) -> dict:
    """One sweep for one measure: per load, each version's runs, neighbour comparisons and
    change points. Shared by /api/sweeps and /api/findings so the two can never disagree."""
    metrics = (metric, *[m for m in TURNS_METRICS if m != metric])
    rep = turns_report(runs, None, metrics)
    if not any(metric in r for rows in rep.runs.values() for r in rows):
        raise ValueError(f"{name} has no {metric}")
    loads = []
    for load in rep.loads:
        arms = [_arm(a, rep.labels[a], [r[metric] for r in rep.runs[(a, load)] if metric in r]) for a in rep.arms]
        points, tested = _change_points(rep.arms, arms)
        loads.append({
            "load": load,
            "arms": arms,
            "neighbours": [_comparison(a, b, dict(results).get(metric), metric)
                           for at, a, b, results in rep.neighbours if at == load],
            "change_points": points,
            "tested_p_values": tested,  # every split the search tested, for the correction (D104)
        })
    return {"experiment": name, "metric": metric, "gpus": sorted(rep.gpus), "loads": loads}


def _capture(r) -> dict:
    """One stored capture, for the games page: which run it is, its file, its metrics."""
    return {"run_id": r.id, "source_file": r.env.get("source_file"), "metrics": r.metrics,
            "trim_start_frame": r.env.get("trim_start_frame"), "trim_cut_s": r.env.get("trim_cut_s"),
            "trim_settled": r.env.get("trim_settled")}


def _mean(values) -> float | None:
    return sum(values) / len(values) if values else None


def _arm(arm: str, label: str, values: list[float]) -> dict:
    """One version at one load: its runs, their average, and the 95% range for that average."""
    n, mean = len(values), _mean(values)
    half = None
    if n >= 2:
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
        half = t_multiplier(n - 1) * sd / math.sqrt(n)
    return {"arm": arm, "label": label, "n": n, "values": values, "mean": mean,
            "low": None if half is None else mean - half, "high": None if half is None else mean + half}


def _comparison(a: str, b: str, c: Comparison | None, metric: str) -> dict | None:
    if c is None:
        return None
    return {"a": a, "b": b, "metric": metric, "mean_a": c.mean_a, "mean_b": c.mean_b, "change_pct": c.change_pct,
            "low_pct": c.low_pct, "high_pct": c.high_pct, "verdict": verdict(metric, c), "n_a": c.n_a, "n_b": c.n_b}


def _change_points(order: list[str], arms: list[dict]) -> list[dict]:
    """Change points over every run in version order, not over the averages: with one
    average per version, a change after the first version could never be found (a segment
    needs 3 values). Each is reported as the first version of the new level."""
    values, owner = [], []
    for a in arms:
        values += a["values"]
        owner += [a["arm"]] * len(a["values"])
    found = search(values, stretches=True)  # second pass for short bumps (D107)
    out = []
    for cp in found.points:
        out.append({"arm": owner[cp.index], "after_arm": owner[cp.index - 1], "before_mean": cp.before_mean,
                    "after_mean": cp.after_mean, "change_pct": cp.change_pct, "p_value": cp.p_value,
                    "inside_a_version": owner[cp.index] == owner[cp.index - 1]})
    return out, found.tested


app = create_app()  # for `uvicorn perfhound.api:app`
