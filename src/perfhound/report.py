"""Reports on a finished study, read back from the database: `perfhound report EXPERIMENT`.

Every results table on the decisions page comes from here, so anyone can rerun the
numbers from the stored runs. Two kinds of study:

  turns   sweeps and A/Bs: several servers taking turns on one card (D60, D62). Per
          arm and load: averages, neighbour comparisons, first against last, every
          server start, GPU temperatures, and whether going first in a round mattered.
  bisect  one commit at a time (D67 to D72): the two ends, each commit in the order it
          was tested with its label worked out again from its stored runs, and the
          confirmation of the culprit against the commit before it.

Each report is calculated first (plain data, which the tests check) and printed
second, so the arithmetic never hides inside print statements.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise

import psycopg

from perfhound.compare import Comparison, compare_runs, verdict

TURNS_METRICS = ("tpot_p50_ms", "ttft_p50_ms", "output_tok_s")
STARTUP_METRICS = ("ready_s", "init_engine_s", "compile_s", "graph_capture_s", "model_load_s", "kv_cache_tokens")


@dataclass
class Run:
    id: int
    workload: str  # "inference" or "startup"
    subject: str
    load: float | None  # users (concurrency) or arrival rate; None for a server start
    env: dict
    metrics: dict[str, float]
    gpu: str  # e.g. "NVIDIA A10 (OCI)"
    started_at: datetime

    @property
    def arm(self) -> str | None:
        return self.env.get("arm", self.env.get("ab_arm"))  # ab_arm: A/Bs from before D62


def load_experiment(conn: psycopg.Connection, name: str) -> tuple[str, list[Run]]:
    """(the experiment's kind, its runs oldest first), in two queries."""
    found = conn.execute("SELECT id, kind FROM experiments WHERE name = %s", (name,)).fetchone()
    if found is None:
        raise ValueError(f"no experiment called {name!r}; `perfhound pull` its files first?")
    experiment_id, kind = found
    rows = conn.execute(
        """
        SELECT r.id, r.workload, r.subject, r.config, r.env, r.started_at,
               m.info->'gpus'->0->>'name', m.info->>'cloud'
        FROM runs r JOIN machines m ON m.id = r.machine_id
        WHERE r.experiment_id = %s
        ORDER BY r.started_at, r.id
        """,
        (experiment_id,),
    ).fetchall()
    metrics: dict[int, dict[str, float]] = {}
    for run_id, metric, value in conn.execute(
        "SELECT run_id, name, value FROM run_metrics WHERE run_id = ANY(%s)", ([r[0] for r in rows],)
    ):
        metrics.setdefault(run_id, {})[metric] = value
    runs = [
        Run(id=rid, workload=workload, subject=subject,
            load=config.get("concurrency", config.get("rate_per_s")), env=env,
            metrics=metrics.get(rid, {}), started_at=started,
            gpu=f"{gpu or 'unknown GPU'}" + (f" ({cloud.removeprefix('CLOUD_PROVIDER_')})" if cloud else ""))
        for rid, workload, subject, config, env, started, gpu, cloud in rows
    ]
    return kind, runs


def _mean(values) -> float:
    values = list(values)
    return statistics.mean(values) if values else float("nan")


# ------------------------------------------------------------------ turns (sweep, A/B)

def version_order(arms) -> list[str]:
    """0.9.0 before 0.13.0 (numbers, not text); flags after the plain version."""
    def key(arm: str):
        version, *flags = arm.split()
        numbers = tuple(int(n) for n in re.findall(r"\d+", version))
        return (numbers or (float("inf"),), version, flags)
    return sorted(arms, key=key)


@dataclass
class TurnsReport:
    arms: list[str]
    loads: list[float]
    gpus: set[str]
    labels: dict[str, str]  # arm -> what it ran, e.g. "A" -> "vllm@0.34.0"
    runs: dict[tuple[str, float], list[dict[str, float]]]  # (arm, load) -> each run's metrics
    neighbours: list[tuple[float, str, str, list[tuple[str, Comparison]]]]  # (load, a, b, comparisons)
    first_last: list[tuple[float, list[tuple[str, Comparison]]]]
    by_position: dict[tuple[float, int], float]  # (load, place in round) -> % off its own arm's average
    starts: list[Run]
    temps: dict[str, tuple[float, float, float]]  # arm -> (start C, end C, end clock MHz)
    metrics: tuple[str, ...] = TURNS_METRICS


def turns_report(runs: list[Run], arms: list[str] | None = None, metrics=TURNS_METRICS) -> TurnsReport:
    measured = [r for r in runs if r.workload == "inference" and r.arm is not None]
    if not measured:
        raise ValueError("no runs taking turns here (no 'arm' recorded); is this a sweep or an A/B?")
    arms = arms or version_order({r.arm for r in measured})
    loads = sorted({r.load for r in measured})
    grouped = {(a, load): [r.metrics for r in measured if r.arm == a and r.load == load] for a in arms for load in loads}

    def comparisons(a, b, load):
        return compare_runs(grouped[(a, load)], grouped[(b, load)], metrics)

    # Order check: does going first (or last) in a round change the result? Each run is
    # measured against its own arm's average, so a slow arm that happened to go first
    # often doesn't look like an order effect.
    arm_mean = {k: _mean(m[metrics[0]] for m in v if metrics[0] in m) for k, v in grouped.items()}
    positions: dict[tuple[float, int], list[float]] = {}
    for r in measured:
        if r.env.get("position") is not None and metrics[0] in r.metrics:
            own = arm_mean[(r.arm, r.load)]
            positions.setdefault((r.load, r.env["position"]), []).append((r.metrics[metrics[0]] - own) / own * 100)

    def temp(arm, when, what):
        return _mean(r.env[when][what] for r in measured if r.arm == arm and r.env.get(when))

    return TurnsReport(
        arms=arms, loads=loads, gpus={r.gpu for r in runs}, metrics=tuple(metrics),
        labels={a: next(r.subject for r in measured if r.arm == a) for a in arms},
        runs=grouped,
        neighbours=[(load, a, b, comparisons(a, b, load)) for load in loads for a, b in pairwise(arms)],
        first_last=[(load, comparisons(arms[0], arms[-1], load)) for load in loads] if len(arms) > 2 else [],
        by_position={k: _mean(v) for k, v in sorted(positions.items())},
        starts=[r for r in runs if r.workload == "startup" and r.arm in arms],
        temps={a: (temp(a, "gpu_start", "temp_c"), temp(a, "gpu_end", "temp_c"), temp(a, "gpu_end", "clock_mhz"))
               for a in arms},
    )


def _short(metric: str) -> str:
    return metric.removesuffix("_ms")  # keep _p50 / _mean: a median and an average can differ a lot


def _comparison_line(results: list[tuple[str, Comparison]]) -> str:
    return " | ".join(f"{_short(m)} {c.change_pct:+.2f}% ({c.low_pct:+.2f} to {c.high_pct:+.2f}) {verdict(m, c)}"
                      for m, c in results)


def format_turns(rep: TurnsReport) -> str:
    named = {a: a if rep.labels[a].endswith(a) else f"{a} ({rep.labels[a]})" for a in rep.arms}
    out = [f"GPU: {', '.join(sorted(rep.gpus))}   arms: {len(rep.arms)}   loads: {', '.join(f'{x:g}' for x in rep.loads)}"]
    for load in rep.loads:
        out += ["", f"=== {load:g} user(s)"]
        for a in rep.arms:
            runs = rep.runs[(a, load)]
            cells = "  ".join(f"{_short(m)} {_mean(r[m] for r in runs if m in r):9.3f}" for m in rep.metrics)
            out.append(f"  {named[a]:<38} n={len(runs):<3} {cells}")
        for at, a, b, results in rep.neighbours:
            if at == load:
                out.append(f"  {a} -> {b}: {_comparison_line(results)}")
        for at, results in rep.first_last:
            if at == load:
                out.append(f"  {rep.arms[0]} -> {rep.arms[-1]} (first to last): {_comparison_line(results)}")
        places = {p: v for (at, p), v in rep.by_position.items() if at == load}
        if places:
            out.append(f"  order check, {_short(rep.metrics[0])} off its arm's average by place in the round: "
                       + ", ".join(f"#{p + 1} {v:+.2f}%" for p, v in places.items()))
    out += ["", "=== server starts: ready, engine setup, compile, CUDA graphs, model load (s), KV cache (tokens)"]
    for a in rep.arms:
        for s in (s for s in rep.starts if s.arm == a):
            m = s.metrics
            cells = "  ".join(f"{m.get(k, float('nan')):7.1f}" for k in STARTUP_METRICS[:-1])
            out.append(f"  {a:<32} #{s.env.get('start_for_arm', '?')}  {cells}  {m.get('kv_cache_tokens', 0):8.0f}"
                       f"  {s.env.get('attention_backend') or ''}")
    out += ["", "=== GPU per arm: temperature at start and end of runs, clock at end"]
    for a, (t0, t1, clock) in rep.temps.items():
        out.append(f"  {a:<32} {t0:5.1f} C -> {t1:5.1f} C   {clock:5.0f} MHz")
    out += ["", "Each comparison: change B vs A, the 95% range for the true change, and the verdict.",
            "Many comparisons at 95% each: about 1 in 20 \"REAL\" results can be luck; treat tiny ones as maybe."]
    return "\n".join(out)


# ------------------------------------------------------------------ bisect

@dataclass
class Tested:
    commit: str
    role: str  # old_end, new_end, step, confirm_before, confirm_culprit
    values: list[float]
    label: str | None = None  # worked out again from the stored runs (steps only)
    start: Run | None = None
    runs: list[Run] = field(default_factory=list)


@dataclass
class BisectReport:
    metric: str
    load: float
    gpus: set[str]
    tested: list[Tested]  # in the order they were started
    culprit: str | None
    confirm: list[tuple[str, Comparison]]  # the commit before vs the culprit, at the confirmation load
    confirm_load: float | None


def bisect_report(runs: list[Run], metric: str | None = None) -> BisectReport:
    from perfhound.bisect import NEW, OLD, UNCLEAR, classify

    starts = [r for r in runs if r.workload == "startup" and r.env.get("bisect_commit")]
    measured = [r for r in runs if r.workload == "inference" and r.env.get("bisect_commit")]
    if not starts:
        raise ValueError("no bisect runs here (no 'bisect_commit' recorded)")
    metric = metric or next((r.env["bisect_metric"] for r in measured if r.env.get("bisect_metric")), None)
    if metric is None:
        raise ValueError("this bisect doesn't record which measure judged it; pass --metric (e.g. ttft_mean_ms)")
    judged_load = next(r.load for r in measured if r.env["bisect_role"] == "old_end")

    tested = []
    for i, s in enumerate(starts):  # each start's runs are the ones before the next start
        until = starts[i + 1].started_at if i + 1 < len(starts) else None
        mine = [r for r in measured if r.env["bisect_commit"] == s.env["bisect_commit"]
                and r.started_at >= s.started_at and (until is None or r.started_at < until)]
        tested.append(Tested(s.env["bisect_commit"], s.env["bisect_role"], [r.metrics[metric] for r in mine],
                             start=s, runs=mine))
    ends = {t.role: t.values for t in tested if t.role in ("old_end", "new_end")}
    for t in tested:
        if t.role == "step":
            t.label = classify(t.values, ends["old_end"], ends["new_end"]).label if len(t.values) >= 2 else UNCLEAR
    news = [t.commit for t in tested if t.label == NEW]
    olds = [t.commit for t in tested if t.label == OLD]
    culprit = next((t.commit for t in tested if t.role == "confirm_culprit"), None)

    before = next((t for t in tested if t.role == "confirm_before"), None)
    after = next((t for t in tested if t.role == "confirm_culprit"), None)
    confirm, confirm_load = [], None
    if before and after and before.runs and after.runs:
        confirm_load = after.runs[0].load
        confirm = compare_runs([r.metrics for r in before.runs], [r.metrics for r in after.runs],
                               ("ttft_mean_ms", "tpot_mean_ms"))
    elif news:  # no confirmation stored: the last commit labelled new is the answer
        culprit = news[-1] if news[-1] not in olds else None
    return BisectReport(metric, judged_load, {r.gpu for r in runs}, tested, culprit, confirm, confirm_load)


def format_bisect(rep: BisectReport) -> str:
    out = [f"GPU: {', '.join(sorted(rep.gpus))}   judged by {rep.metric} at {rep.load:g} user(s)", ""]
    out.append(f"  {'#':>2}  {'commit':<10} {'role':<16} {'average':>9} {'runs':>4}  label   start (s)")
    step = 0
    for t in rep.tested:
        step += t.role == "step"
        number = f"{step:>2}" if t.role == "step" else "  "
        ready = t.start.metrics.get("ready_s", float("nan")) if t.start else float("nan")
        out.append(f"  {number}  {t.commit[:9]:<10} {t.role:<16} {_mean(t.values):>9.3f} {len(t.values):>4}  "
                   f"{t.label or '':<7} {ready:7.1f}")
    out.append("")
    out.append(f"culprit: {rep.culprit[:9] if rep.culprit else 'not settled'} "
               f"after {sum(t.role == 'step' for t in rep.tested)} tests")
    if rep.confirm:
        out.append(f"confirmation at {rep.confirm_load:g} user(s), the commit before vs the culprit: "
                   + _comparison_line(rep.confirm))
    out.append("Labels are worked out again from the stored runs, against the two ends measured on this card.")
    return "\n".join(out)


# ------------------------------------------------------------------ entry point

def report(conn: psycopg.Connection, experiment: str, arms: list[str] | None = None,
           metric: str | None = None) -> str:
    kind, runs = load_experiment(conn, experiment)
    if kind == "bisect":
        return format_bisect(bisect_report(runs, metric))
    if kind in ("sweep", "ab"):
        metrics = (metric, *[m for m in TURNS_METRICS if m != metric]) if metric else TURNS_METRICS
        return format_turns(turns_report(runs, arms, metrics))
    raise ValueError(f"{experiment} is a {kind!r} study; use `perfhound noise --analyze-only` or `perfhound compare`")
