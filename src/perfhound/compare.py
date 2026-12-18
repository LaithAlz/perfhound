"""Compare two groups of runs: is B really different from A, or is the gap just noise?

The idea, in one sentence: look at the gap between the two averages, and put a
"could be off by" range around it (a 95% confidence interval). If the whole range is
on one side of zero, the change is real. If it crosses zero, we can't tell yet, and
we say roughly how many runs per side would settle it.

The range comes from Welch's t-test: it uses how much each group wobbles and how many
runs each has. More runs, or less wobble, means a narrower range. It assumes runs are
independent and roughly bell-shaped; one freak run can pull an average, which is why a
rank-based test is a possible later addition.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import psycopg

from perfhound.noise import REPORT_METRICS, mde_pct, t_multiplier

# For these, a bigger number is good. For everything else (latencies), smaller is good.
HIGHER_IS_BETTER = {
    "output_tok_s", "req_s", "goodput_req_s", "slo_attainment",
    # games: frames per second, made and shown, and both kinds of lows (D76)
    *(f"{side}{m}" for side in ("", "display_") for m in
      ("avg_fps", "low1_pct_fps", "low1_avg_fps", "low01_pct_fps", "low01_avg_fps")),
}

MAX_RUNS_SUGGESTED = 500


@dataclass
class Comparison:
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    change_pct: float  # (B - A) / A, in percent
    low_pct: float  # the "could be off by" range around change_pct
    high_pct: float
    clear: bool  # True when the range doesn't cross zero
    runs_needed: int | None  # per side, to catch a change this size; None if hopeless


def compare(a: list[float], b: list[float], confidence: float = 0.95) -> Comparison:
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n_a, n_b = len(a_arr), len(b_arr)
    if n_a < 2 or n_b < 2:
        raise ValueError("need at least 2 runs in each group")

    # 1. The gap between the averages, as a percentage of A.
    mean_a, mean_b = float(a_arr.mean()), float(b_arr.mean())
    change_pct = (mean_b - mean_a) / mean_a * 100

    # 2. How uncertain is that gap? Each group's average is uncertain by
    #    (its wobble squared / its run count); the gap's uncertainty combines both.
    var_a = a_arr.var(ddof=1) / n_a
    var_b = b_arr.var(ddof=1) / n_b
    gap_uncertainty = math.sqrt(var_a + var_b)

    # 3. Widen it into a 95% range (or 99%, stricter). With few runs we are less sure
    #    of the wobble itself, so the multiplier (t) is bigger than the usual 1.96.
    t = t_multiplier(_welch_df(var_a, var_b, n_a, n_b), confidence)
    margin_pct = t * gap_uncertainty / mean_a * 100
    low_pct, high_pct = change_pct - margin_pct, change_pct + margin_pct

    # 4. The rule: if the whole range is on one side of zero, the change is real.
    clear = low_pct > 0 or high_pct < 0

    return Comparison(
        n_a=n_a,
        n_b=n_b,
        mean_a=mean_a,
        mean_b=mean_b,
        change_pct=change_pct,
        low_pct=low_pct,
        high_pct=high_pct,
        clear=clear,
        runs_needed=None if clear else _runs_needed(a_arr, b_arr, abs(change_pct)),
    )


def _welch_df(var_a: float, var_b: float, n_a: int, n_b: int) -> int:
    """Effective number of runs behind the uncertainty, rounded down to be cautious."""
    if var_a + var_b == 0:
        return n_a + n_b - 2
    df = (var_a + var_b) ** 2 / (var_a**2 / (n_a - 1) + var_b**2 / (n_b - 1))
    return max(1, math.floor(df))


def _runs_needed(a: np.ndarray, b: np.ndarray, change_pct: float) -> int | None:
    """Runs per side for a change of this size to be caught 80% of the time.

    Uses the same MDE formula as the noise report, run backwards: find the smallest n
    whose detectable change is no bigger than the change we saw.
    """
    if change_pct == 0:
        return None
    cv = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) / a.mean()
    for n in range(2, MAX_RUNS_SUGGESTED + 1):
        if mde_pct(cv, n) <= change_pct:
            return n
    return None


def verdict(metric: str, c: Comparison) -> str:
    if c.clear:
        went_up = c.change_pct > 0
        better = went_up == (metric in HIGHER_IS_BETTER)
        return f"REAL: {'better' if better else 'worse'}"
    if c.runs_needed is None:
        return "can't tell: no change visible"
    return f"can't tell: try ~{c.runs_needed} runs each"


# ---------------------------------------------------------------- picking runs

_SELECTOR = re.compile(r"^(?P<exp>[^@\[\]]+)(@(?P<load>[\d.]+))?(\[(?P<start>-?\d*):(?P<end>-?\d*)\])?$")


@dataclass
class Selector:
    """Which runs to use, written like `aa-mac-v1@4[:8]`.

    experiment name, then optionally @load point (concurrency or arrival rate),
    then optionally a Python-style slice over the runs in time order.
    """

    experiment: str
    load: float | None = None
    start: int | None = None
    end: int | None = None

    @classmethod
    def parse(cls, text: str) -> Selector:
        m = _SELECTOR.match(text.strip())
        if not m:
            raise ValueError(f"bad run selector {text!r}; expected EXPERIMENT[@LOAD][[start:end]]")
        num = lambda s: int(s) if s else None  # noqa: E731
        return cls(
            experiment=m["exp"],
            load=float(m["load"]) if m["load"] else None,
            start=num(m["start"]),
            end=num(m["end"]),
        )


def load_runs(conn: psycopg.Connection, sel: Selector) -> list[dict[str, float]]:
    """Each selected run's summary metrics, oldest first."""
    rows = conn.execute(
        """
        SELECT r.id, r.config, m.name, m.value
        FROM runs r
        JOIN experiments e ON e.id = r.experiment_id
        JOIN run_metrics m ON m.run_id = r.id
        WHERE e.name = %s AND r.workload = 'inference'  -- not server starts
        ORDER BY r.started_at, r.id
        """,
        (sel.experiment,),
    ).fetchall()
    runs: dict[int, dict[str, float]] = {}
    for run_id, config, name, value in rows:
        load = config.get("concurrency", config.get("rate_per_s"))
        if sel.load is not None and load != sel.load:
            continue
        runs.setdefault(run_id, {})[name] = value
    selected = list(runs.values())[sel.start : sel.end]
    if not selected:
        raise ValueError(f"no runs match {sel}")
    return selected


def compare_runs(
    a_runs: list[dict[str, float]], b_runs: list[dict[str, float]], metrics=REPORT_METRICS
) -> list[tuple[str, Comparison]]:
    out = []
    for metric in metrics:
        a = [r[metric] for r in a_runs if metric in r]
        b = [r[metric] for r in b_runs if metric in r]
        # A change in percent needs A's average to be non-zero (0 stutters a minute, say);
        # such a metric is left out here, and the averages are still shown by the reports.
        if len(a) >= 2 and len(b) >= 2 and np.mean(a) != 0:
            out.append((metric, compare(a, b)))
    return out


def format_comparison(a_label: str, b_label: str, results: list[tuple[str, Comparison]]) -> str:
    n_a, n_b = (results[0][1].n_a, results[0][1].n_b) if results else (0, 0)
    lines = [
        f"A = {a_label} ({n_a} runs)    B = {b_label} ({n_b} runs)",
        "",
        f"{'metric':<14}{'A avg':>10}{'B avg':>10}{'change':>9}   {'could really be':<19}verdict",
    ]
    for metric, c in results:
        lines.append(
            f"{metric:<14}{c.mean_a:>10.2f}{c.mean_b:>10.2f}{c.change_pct:>+8.1f}%   "
            f"{f'{c.low_pct:+.1f}% to {c.high_pct:+.1f}%':<19}{verdict(metric, c)}"
        )
    lines += [
        "",
        "change = B vs A.  could really be = 95% range for the true change.",
        "REAL when that range doesn't cross zero; otherwise it could be noise.",
    ]
    return "\n".join(lines)
