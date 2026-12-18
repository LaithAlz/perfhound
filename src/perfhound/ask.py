"""`perfhound ask "question"`: an agent that answers questions about the stored results.

The loop (D83):
  1. Send Haiku (D84) the question, the database layout, and the three tools (D85).
  2. Haiku either asks for tools or replies. Each tool it asks for runs here, as the
     read-only database user (D86), and its result goes back to Haiku. Repeat.
  3. When Haiku replies, every number in the reply is checked against the question and
     the tool results (D87). If some are missing, Haiku is told which, once; if they
     still fail, they are marked [not in results].
  4. At most MAX_CALLS calls to Haiku per question (D88); then it stops and says so.

Every answer comes back with the steps taken (each query and what it returned), so a
person can see how the numbers were found, and with the tokens used and the cost.

The model client is passed in, so tests drive the loop with a scripted fake Haiku and
spend nothing.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from perfhound import analytics

MODEL = "claude-haiku-5-5"
MAX_CALLS = 8
MAX_TOKENS = 4_000
PROJECT = Path(__file__).resolve().parents[2]

# US dollars per million tokens, (input, output), for prompts up to 100,000 tokens (ours
# are far smaller). Cache reads cost a tenth of input, cache writes 1.25 times input.
# From Anthropic's price list, checked 2026-12-18.
PRICES: dict[str, tuple[float, float]] = {"claude-haiku-5-5": (0.10, 0.50)}

SYSTEM = """You answer questions about perfhound, a benchmark results database for vLLM \
(an LLM inference server, measured on GPUs) and for game frame times. Use the tools; \
never guess.

The database (PostgreSQL):
- experiments(id, name, kind, info JSONB): one study. kind is sweep (many versions taking turns on one \
GPU), ab (two servers taking turns), bisect (searching commits), noise (repeats of one \
setup), soak (warm-up runs), crosscheck, game. info: bisect_metric and bisect_load (what a \
bisect judged by); synthetic (true for generated game captures) with answer_key; source \
(where shared captures came from).
- bisect_commits(experiment_id, position, commit): every commit a bisect searched, in order \
(position 0 is the known-old end). COUNT(*) per experiment is the number of commits searched.
- runs(id, experiment_id, machine_id, workload, subject, config JSONB, env JSONB, \
repeat_idx, started_at, finished_at, wall_s): one measured run. workload is inference, \
startup (a server start) or game. subject is what was measured, e.g. 'vllm@0.24.0', or the \
game's name.
  config: concurrency (number of users, stored as a decimal: compare with \
(config->>'concurrency')::float = 4), requests, output_tokens, model, mode; for games tool \
and chosen settings.
  env: arm (the setup's label in a sweep, e.g. '0.24.0' or '0.23.0 --no-async-scheduling'), \
bisect_commit, bisect_role, position, gpu_start/gpu_end (temp_c, clock_mhz), \
trim_settled (games).
- run_metrics(run_id, name, value): one number per run and name. Inference: ttft_mean_ms, \
ttft_p50_ms, ttft_p90_ms, ttft_p99_ms (time to first token), tpot_mean_ms, tpot_p50_ms \
(time per output token after the first), itl_* (gap between chunks), e2e_* (whole request), \
output_tok_s, req_s, goodput_req_s, slo_attainment, error_rate. Server starts: ready_s, \
compile_s, model_load_s, kv_cache_tokens. Games: avg_fps, low1_avg_fps, low1_pct_fps, \
stutters_per_min, display_avg_fps, dropped_pct.
- machines(id, fingerprint, info JSONB): info->'gpus'->0->>'name' for GPUs, info->>'gpu' \
for game PCs.
- inference_requests (one row per request) and game_frames (raw frame times): large; \
prefer run_metrics.

Rules:
1. Every number in your reply must be copied from a tool result or the question. Rounding \
is fine. Do not do arithmetic yourself: for a difference or a percentage change between \
two groups of runs, call compare (it also says whether the change is real or noise); for \
anything else, compute it in SQL.
2. "Is A faster than B" or "did X change" needs compare, not two averages.
3. Compare runs only within one experiment: its runs took turns on the same GPU, so card \
differences cancel out. If several experiments hold the data, compare within each one \
separately and report each result. Pool across experiments only when the question asks to.
4. When a query returns 0 rows or an error, fix the query and try again.
5. Reply in a few plain sentences. Say which experiment and metric you used. No numbered \
lists or tables."""

TOOLS = [
    {
        "name": "run_sql",
        "description": "Run one read-only SQL query (PostgreSQL) on the perfhound database. "
                       f"Returns at most {analytics.MAX_ROWS} rows; queries stop after "
                       f"{analytics.TIMEOUT_S} seconds. Aggregate rather than fetching raw rows.",
        "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
    },
    {
        "name": "compare",
        "description": "Is group B really different from group A? Welch test on one metric over two "
                       "lists of run ids (find them with run_sql first; at least 2 runs a side). Returns "
                       "both averages, the change in percent with its 95% range, and a verdict.",
        "input_schema": {
            "type": "object",
            "properties": {
                "a_run_ids": {"type": "array", "items": {"type": "integer"}},
                "b_run_ids": {"type": "array", "items": {"type": "integer"}},
                "metric": {"type": "string", "description": "a run_metrics name, e.g. ttft_mean_ms"},
            },
            "required": ["a_run_ids", "b_run_ids", "metric"],
        },
    },
    {
        "name": "report",
        "description": "The standard perfhound report for one experiment (sweep, ab, bisect or game): "
                       "averages per setup and comparisons between them.",
        "input_schema": {
            "type": "object",
            "properties": {
                "experiment": {"type": "string"},
                "metric": {"type": "string", "description": "optional: the measure to list first"},
            },
            "required": ["experiment"],
        },
    },
]


@dataclass
class Step:
    tool: str
    input: dict
    result: str
    is_error: bool


@dataclass
class Answer:
    question: str
    text: str
    steps: list[Step] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)  # numbers still not found after the retry
    stopped: bool = False  # hit MAX_CALLS
    calls: int = 0
    tokens: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0, "cache_read": 0,
                                                            "cache_write": 0})

    @property
    def cost_usd(self) -> float | None:
        if MODEL not in PRICES:
            return None
        price_in, price_out = PRICES[MODEL]
        t = self.tokens
        return (t["input"] * price_in + t["cache_read"] * price_in * 0.1
                + t["cache_write"] * price_in * 1.25 + t["output"] * price_out) / 1e6


def ask(question: str, client=None, conn=None) -> Answer:
    client = client or _client()
    conn = conn or analytics.reader_connect()
    answer = Answer(question, "")
    messages = [{"role": "user", "content": question}]
    retried = False

    while answer.calls < MAX_CALLS:
        response = client.messages.create(
            model=MODEL, max_tokens=MAX_TOKENS, tools=TOOLS, messages=messages,
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        )
        answer.calls += 1
        _count(answer, response.usage)
        messages.append({"role": "assistant", "content": response.content})

        uses = [b for b in response.content if b.type == "tool_use"]
        if uses:
            results = []
            for use in uses:
                out = _run_tool(conn, use.name, use.input)
                answer.steps.append(Step(use.name, use.input, out.text, out.is_error))
                results.append({"type": "tool_result", "tool_use_id": use.id, "content": out.text,
                                "is_error": out.is_error})
            messages.append({"role": "user", "content": results})
            continue

        text = "".join(b.text for b in response.content if b.type == "text").strip()
        bad = analytics.unverified(text, [question, *(s.result for s in answer.steps)])
        if bad and not retried:  # D87: tell it once which numbers were not found
            retried = True
            messages.append({"role": "user", "content":
                             f"These numbers in your reply are not in any tool result: {', '.join(bad)}. "
                             "Rewrite the reply using only numbers copied from tool results, or call a "
                             "tool to compute them."})
            continue
        answer.text, answer.unverified = analytics.mark(text, bad), bad
        return answer

    answer.stopped = True
    answer.text = f"Stopped: {MAX_CALLS} calls to the model without a checked answer. The steps so far are below."
    return answer


def _run_tool(conn, name: str, args: dict) -> analytics.ToolResult:
    try:
        if name == "run_sql":
            return analytics.run_sql(conn, args["sql"])
        if name == "compare":
            return analytics.compare_tool(conn, args["a_run_ids"], args["b_run_ids"], args["metric"])
        if name == "report":
            return analytics.report_tool(conn, args["experiment"], args.get("metric"))
    except (KeyError, TypeError) as e:
        return analytics.ToolResult(f"bad input for {name}: {e}", is_error=True)
    return analytics.ToolResult(f"no tool called {name}", is_error=True)


def _count(answer: Answer, usage) -> None:
    t = answer.tokens
    t["input"] += usage.input_tokens
    t["output"] += usage.output_tokens
    t["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0
    t["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0) or 0


# ------------------------------------------------------------------ the API key (D89)

def _client():
    import anthropic

    return anthropic.Anthropic(api_key=api_key())


def api_key(project: Path = PROJECT) -> str:
    """ANTHROPIC_API_KEY from the environment, or else from the project's .env file.

    .env is read only when git confirms it is ignored: commits use `git add -A`, so a
    missing ignore rule would put the key into git history. Better to stop here.
    """
    import os

    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    env = project / ".env"
    if not env.exists():
        raise RuntimeError(f"no API key: put ANTHROPIC_API_KEY=... in {env}")
    ignored = subprocess.run(["git", "check-ignore", "-q", str(env)], cwd=project).returncode == 0
    if not ignored:
        raise RuntimeError(f"{env} is not ignored by git; add .env to .gitignore before using it")
    for line in env.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "ANTHROPIC_API_KEY" and value.strip():
            return value.strip()
    raise RuntimeError(f"ANTHROPIC_API_KEY is empty in {env}")


# ------------------------------------------------------------------ printing

def format_answer(a: Answer) -> str:
    out = []
    for i, s in enumerate(a.steps, 1):
        call = s.input.get("sql") if s.tool == "run_sql" else json.dumps(s.input)
        result = s.result if len(s.result) < 1_500 else s.result[:1_500] + "\n..."
        out += [f"--- step {i}: {s.tool}{' (error)' if s.is_error else ''}", call, ">>>", result, ""]
    out += ["=== answer", a.text, ""]
    cost = f", ${a.cost_usd:.4f}" if a.cost_usd is not None else ""
    t = a.tokens
    out.append(f"{a.calls} model calls, {t['input'] + t['cache_read'] + t['cache_write']:,} tokens in, "
               f"{t['output']:,} out{cost}" + ("  (stopped at the step limit)" if a.stopped else ""))
    if a.unverified:
        out.append(f"Not found in any result, even after one retry: {', '.join(a.unverified)}")
    return "\n".join(out)
