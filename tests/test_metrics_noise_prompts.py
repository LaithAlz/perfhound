import math

import numpy as np

from perfhound.harness.client import RequestResult
from perfhound.harness.load import poisson_offsets
from perfhound.harness.metrics import summarize
from perfhound.harness.prompts import make_prompts
from perfhound.noise import mde_pct, spearman


def _req(idx, ttft, e2e, out=11, warmup=False):
    return RequestResult(idx=idx, warmup=warmup, ttft_ms=ttft, e2e_ms=e2e, output_tokens=out, n_chunks=out)


def test_summary_excludes_warmup_and_computes_tpot():
    results = [_req(0, 1000, 5000, warmup=True)] + [_req(i, 100, 200) for i in range(1, 5)]
    m = summarize(results, wall_s=1.0)
    assert m["n_requests"] == 4
    assert m["ttft_p50_ms"] == 100
    assert m["tpot_p50_ms"] == 10  # (200 - 100) / (11 - 1)
    assert m["output_tok_s"] == 44


def test_output_length_check_flags_short_outputs():
    m = summarize([_req(0, 10, 20, out=11), _req(1, 10, 20, out=4)], wall_s=1.0, requested_tokens=11)
    assert m["output_len_ok_frac"] == 0.5


def test_errors_count_against_error_rate():
    bad = RequestResult(idx=3, warmup=False, error="HTTP 500")
    m = summarize([_req(1, 100, 200), _req(2, 100, 200), bad], wall_s=1.0)
    assert math.isclose(m["error_rate"], 1 / 3)
    assert m["n_ok"] == 2


def test_goodput_counts_only_requests_meeting_slo():
    results = [_req(0, 50, 150), _req(1, 500, 600)]
    m = summarize(results, wall_s=2.0, slo_ttft_ms=100)
    assert m["slo_attainment"] == 0.5
    assert m["goodput_req_s"] == 0.5


def test_prompts_share_body_but_never_prefix():
    a = make_prompts(3, 50, seed=7, nonce_seed=1)
    b = make_prompts(3, 50, seed=7, nonce_seed=2)
    body = lambda p: p.split("]", 1)[1]
    assert [body(p) for p in a] == [body(p) for p in b]  # same content across repeats
    assert all(x[:18] != y[:18] for x, y in zip(a, b))  # different from the first characters
    assert len({p[:18] for p in a}) == 3  # unique within a run too


def test_poisson_offsets_rate_and_determinism():
    offs = poisson_offsets(5000, rate_per_s=10, seed=3)
    assert offs == poisson_offsets(5000, rate_per_s=10, seed=3)
    assert abs(5000 / offs[-1] - 10) < 0.5


def test_mde_uses_t_quantiles_and_shrinks_with_more_runs():
    # n=5 per side -> df=8 -> t_0.975=2.306, t_0.80=0.889
    assert math.isclose(mde_pct(0.05, 5), (2.306 + 0.889) * math.sqrt(2 / 5) * 5, rel_tol=1e-6)
    # small samples must cost more than the normal approximation claims
    assert mde_pct(0.05, 3) > (1.959964 + 0.841621) * math.sqrt(2 / 3) * 5
    assert mde_pct(0.05, 10) < mde_pct(0.05, 5) < mde_pct(0.05, 3)


def test_spearman_detects_monotonic_drift():
    x = np.arange(10)
    assert spearman(x, x**2) > 0.99
    assert spearman(x, -x) < -0.99
