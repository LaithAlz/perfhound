"""A/A noise analysis: run the identical config many times and see how much it moves.

Nothing changed between the runs, so every difference is noise. Three questions:

1. How big is the noise?  Coefficient of variation (CV) = SD / mean of a metric across runs.

2. So what is the smallest change we could detect?  Minimum detectable effect (MDE) for
   comparing n runs of A against n runs of B with a two-sided t-test at 5% false-alarm
   rate and 80% power:
       MDE = (t_0.975 + t_0.80) * sqrt(2 / n) * CV,   df = 2n - 2
   With few runs the t-distribution has fat tails, so these quantiles are larger than the
   normal ones (2.78 + 0.94 at n=3 vs 1.96 + 0.84). Using the normal values would promise
   a sensitivity we do not have. This is the number that decides how many repeats a
   comparison needs, and so how much machine time it costs. It is the starting point
   for adaptive repeats later. It assumes runs are independent and roughly normal; tail
   metrics such as p99 are the least normal, so treat their MDE as a rough guide.

3. Where does the noise come from?  Compare the spread of run means with what the
   within-run spread alone would predict (within-run SD / sqrt(requests per run)).
   Ratio near 1: noise is per-request jitter, so longer runs help.
   Ratio well above 1: something shifts between runs (thermal, background work,
   server state), so more runs help and longer runs do not.

Plus a drift check: Spearman rank correlation between run order and the metric. A
strong correlation means the machine drifted during the study (for example, warming up).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import psycopg

Z_ALPHA = 1.959964  # two-sided 5%, normal
Z_BETA = 0.841621  # 80% power, normal

# Student's t quantiles for df = 1..30 (standard table values).
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
_T80 = (1.376, 1.061, 0.978, 0.941, 0.920, 0.906, 0.896, 0.889, 0.883, 0.879,
        0.876, 0.873, 0.870, 0.868, 0.866, 0.865, 0.863, 0.862, 0.861, 0.860,
        0.859, 0.858, 0.858, 0.857, 0.856, 0.856, 0.855, 0.855, 0.854, 0.854)


# t_0.995, for 99% ranges (used when we peek at results several times).
_T995 = (63.657, 9.925, 5.841, 4.604, 4.032, 3.707, 3.499, 3.355, 3.250, 3.169,
         3.106, 3.055, 3.012, 2.977, 2.947, 2.921, 2.898, 2.878, 2.861, 2.845,
         2.831, 2.819, 2.807, 2.797, 2.787, 2.779, 2.771, 2.763, 2.756, 2.750)
Z_995 = 2.575829


def t_multiplier(df: int, confidence: float = 0.95) -> float:
    """How many 'uncertainties' wide a two-sided range must be: about 2 for 95%, 2.6 for 99%."""
    if df < 1:
        raise ValueError("need at least 2 runs per side")
    if confidence == 0.95:
        return _T975[df - 1] if df <= len(_T975) else Z_ALPHA
    if confidence == 0.99:
        return _T995[df - 1] if df <= len(_T995) else Z_995
    raise ValueError("confidence must be 0.95 or 0.99")


def t_quantiles(df: int) -> tuple[float, float]:
    """(t_0.975, t_0.80) for df degrees of freedom; normal values beyond the table."""
    if df < 1:
        raise ValueError("need at least 2 runs per side")
    if df <= len(_T975):
        return _T975[df - 1], _T80[df - 1]
    return Z_ALPHA, Z_BETA


def mde_pct(cv: float, n_per_side: int) -> float:
    t_alpha, t_beta = t_quantiles(2 * n_per_side - 2)
    return (t_alpha + t_beta) * math.sqrt(2.0 / n_per_side) * cv * 100.0


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


@dataclass
class MetricNoise:
    config_label: str
    metric: str
    n_runs: int
    mean: float
    sd: float
    cv: float
    mde_n3: float
    mde_n5: float
    mde_n10: float
    drift_rho: float


@dataclass
class SourceOfNoise:
    config_label: str
    metric: str
    between_run_sd: float
    expected_from_within: float
    ratio: float


# Tail metrics need enough samples behind them. TTFT has one value per request, so with
# 32 requests per run its p99 is just the slowest request: we report p90 (about the 3rd
# slowest) until runs are long enough, which on the GPU they will be. ITL keeps p99
# because it has one value per token gap: about 4,000 per run.
REPORT_METRICS = ("ttft_p50_ms", "ttft_p90_ms", "tpot_p50_ms", "itl_p99_ms", "output_tok_s", "req_s")


def _config_label(config: dict) -> str:
    if config.get("mode") == "open":
        return f"open rate={config.get('rate_per_s'):g}/s"
    return f"closed c={config.get('concurrency'):g}"


def analyze(conn: psycopg.Connection, experiment: str) -> tuple[list[MetricNoise], list[SourceOfNoise]]:
    rows = conn.execute(
        """
        SELECT r.id, r.config_key, r.config, r.started_at, m.name, m.value
        FROM runs r
        JOIN experiments e ON e.id = r.experiment_id
        JOIN run_metrics m ON m.run_id = r.id
        WHERE e.name = %s AND r.workload = 'inference'  -- not server starts
        ORDER BY r.started_at
        """,
        (experiment,),
    ).fetchall()
    if not rows:
        raise ValueError(f"no runs found for experiment {experiment!r}")

    by_config: dict[str, dict] = {}
    for run_id, key, config, started_at, name, value in rows:
        group = by_config.setdefault(key, {"config": config, "runs": {}})
        group["runs"].setdefault(run_id, {"started_at": started_at})[name] = value

    noise: list[MetricNoise] = []
    for group in by_config.values():
        label = _config_label(group["config"])
        runs = sorted(group["runs"].values(), key=lambda r: r["started_at"])
        for metric in REPORT_METRICS:
            values = np.array([r[metric] for r in runs if metric in r], dtype=float)
            if len(values) < 2:
                continue
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            cv = sd / mean if mean else float("nan")
            noise.append(
                MetricNoise(
                    config_label=label,
                    metric=metric,
                    n_runs=len(values),
                    mean=mean,
                    sd=sd,
                    cv=cv,
                    mde_n3=mde_pct(cv, 3),
                    mde_n5=mde_pct(cv, 5),
                    mde_n10=mde_pct(cv, 10),
                    drift_rho=spearman(np.arange(len(values)), values),
                )
            )

    sources = _sources_of_noise(conn, experiment)
    return noise, sources


def _sources_of_noise(conn: psycopg.Connection, experiment: str) -> list[SourceOfNoise]:
    """Between-run SD of per-run mean TTFT/TPOT vs. what within-run jitter predicts."""
    rows = conn.execute(
        """
        SELECT r.config, r.id,
               avg(q.ttft_ms), stddev_samp(q.ttft_ms),
               avg((q.e2e_ms - q.ttft_ms) / nullif(q.output_tokens - 1, 0)),
               stddev_samp((q.e2e_ms - q.ttft_ms) / nullif(q.output_tokens - 1, 0)),
               count(*)
        FROM runs r
        JOIN experiments e ON e.id = r.experiment_id
        JOIN inference_requests q ON q.run_id = r.id
        WHERE e.name = %s AND NOT q.warmup AND q.error IS NULL
        GROUP BY r.config, r.id
        """,
        (experiment,),
    ).fetchall()
    grouped: dict[str, list] = {}
    for config, _run_id, ttft_mean, ttft_sd, tpot_mean, tpot_sd, n in rows:
        grouped.setdefault(_config_label(config), []).append((ttft_mean, ttft_sd, tpot_mean, tpot_sd, n))

    out: list[SourceOfNoise] = []
    for label, runs in grouped.items():
        if len(runs) < 2:
            continue
        for metric, mean_i, sd_i in (("ttft_mean_ms", 0, 1), ("tpot_mean_ms", 2, 3)):
            means = np.array([r[mean_i] for r in runs if r[mean_i] is not None], dtype=float)
            sds = np.array([r[sd_i] for r in runs if r[sd_i] is not None], dtype=float)
            ns = np.array([r[4] for r in runs], dtype=float)
            if len(means) < 2 or len(sds) == 0:
                continue
            between = float(means.std(ddof=1))
            expected = float(np.sqrt(np.mean(sds**2)) / np.sqrt(np.mean(ns)))
            out.append(
                SourceOfNoise(
                    config_label=label,
                    metric=metric,
                    between_run_sd=between,
                    expected_from_within=expected,
                    ratio=between / expected if expected else float("nan"),
                )
            )
    return out


def format_report(noise: list[MetricNoise], sources: list[SourceOfNoise]) -> str:
    lines = [
        "Noise per metric (A/A: identical config, every difference is noise)",
        f"{'config':<18}{'metric':<15}{'runs':>5}{'mean':>11}{'CV':>8}"
        f"{'MDE n=3':>9}{'n=5':>8}{'n=10':>8}{'drift':>8}",
    ]
    for r in noise:
        lines.append(
            f"{r.config_label:<18}{r.metric:<15}{r.n_runs:>5}{r.mean:>11.2f}{r.cv * 100:>7.2f}%"
            f"{r.mde_n3:>8.1f}%{r.mde_n5:>7.1f}%{r.mde_n10:>7.1f}%{r.drift_rho:>8.2f}"
        )
    lines += [
        "",
        "MDE = smallest change detectable with n runs per side (5% false alarms, 80% power).",
        "drift = Spearman correlation of the metric with run order (|drift| > 0.5 is suspicious).",
        "",
        "Where the noise comes from",
        f"{'config':<18}{'metric':<15}{'between-run SD':>16}{'expected':>11}{'ratio':>8}",
    ]
    for s in sources:
        lines.append(
            f"{s.config_label:<18}{s.metric:<15}{s.between_run_sd:>16.3f}"
            f"{s.expected_from_within:>11.3f}{s.ratio:>8.2f}"
        )
    lines.append(
        "ratio ~1: per-request jitter (longer runs help). ratio >> 1: run-to-run shifts (more runs help)."
    )
    return "\n".join(lines)
