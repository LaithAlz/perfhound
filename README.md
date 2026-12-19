# perfhound

perfhound benchmarks GPU workloads, decides which performance changes are real and which are noise, and finds the commit that caused them. It covers two kinds of workload: LLM inference with vLLM on an NVIDIA A10, and frame-time captures from games.

![Bisect page: the search closing in on commit c4fd979](docs/images/bisect.png)

## What it found

**vLLM 0.14.0 made first-token time slower, and it stayed slower.** With 4 users at once, Llama 3.1 8B on an A10 took 202 ms to its first token on 0.13.0, 224 ms on 0.14.0 (+11.3%), and 230 ms on average across 0.14.0 to 0.20.0 (+14.2%). The same release made each later token 2.2% faster, so it was a trade-off, not a plain bug. The sweep ran each version in turn on one GPU, so drift in the card cancels out.

**Commit c4fd979 made first-token time 13.2% faster.** vLLM 0.24.0 cut first-token time by 13.6%, and 559 commits separate it from 0.23.0. The bisect tested 9 of them, halving the suspects each time (559, 279, 140 ... 2, 1), and named c4fd979. Fresh runs of c4fd979 against the commit just before it confirmed the 13.2%. Before trusting the bisect on that unknown case, I ran it on a change whose answer I already knew. It searched 667 commits and landed on the right one, c2ff33c, at position 295.

**A gaming CPU scheduler made the worst frames better and left the average alone.** Ten real MangoHud captures of Rust on Linux, shared on [FlightlessSomething](https://flightlesssomething.ambrosia.one/benchmark/2873), compare the default EEVDF scheduler with scx_rustgame, 5 runs each. Average fps: 313.6 against 314.7, too close to call. The 1% low improved by 5.8% and passed the noise test. A ~14 ms hitch every 2.1 s shows up under both schedulers, which points at the game rather than the scheduler.

**The analysis recovers a planted answer.** A synthetic study makes driver B 4.76% slower with 4 stutters per capture against 1, then runs the capture files through the normal import. perfhound reports -5.31%, with a 95% range of -6.20% to -4.43% that contains the planted value, and flags the extra stutters. The study is labelled synthetic everywhere it appears.

## How it decides what is real

A benchmark number on its own says little, because identical runs differ. Every result here goes through the same checks.

- **Noise first.** Repeating one configuration measures how much identical runs wobble. From that, perfhound computes the smallest change that n runs per side can detect (the MDE), so a "no change" result says how small a change it could have missed.
- **A range, not a yes or no.** Two groups of runs are compared with a 95% range for the true difference (Welch's t). If the range is entirely on one side of zero the change is real; otherwise the report says how many runs would settle it.
- **Repeat until clear.** A/B tests check the answer only after 3, 6, 12 and 24 rounds, at a stricter 99% bar. Checking after every round would call two identical servers different sooner or later.
- **Change points in a history.** For a series of versions, it tries every split, scores the gap against the wobble, and keeps a split only if fewer than 1% of shuffled histories score as high. The method follows MongoDB's published approach ([Daly et al., ICPE 2020](https://arxiv.org/abs/2003.00584)) and Apache Otava. A single split cannot see a short bump that comes back down (0.20.0's first token, 15% slower between two normal versions), so where splits find nothing, a second pass tests every stretch against the rest ([circular binary segmentation](https://doi.org/10.1093/biostatistics/kxh008)). Run as the first pass instead, it hid the 0.14.0 regression: more places to look make luck look better too. Because the search runs many tests (73 across the sweeps), the findings are corrected for that with Benjamini-Hochberg: all 25 still pass, with under 5% expected to be flukes. Changes under 1% are listed apart as real but too small to act on.
- **Bisect with confirmation.** Each commit's result is judged against the levels measured at both ends. The culprit is then re-measured against the commit just before it, with fresh runs.
- **Game captures.** One capture counts as one measurement, because frames within a capture are not independent. Loading screens and warm-up are found and cut automatically. A stutter is a frame more than twice the median of the 20 before it. Both kinds of 1% low are reported: the percentile shows where the bad frames start, and the average of the worst 1% shows how bad they get.

## The dashboard

Four pages, served by a FastAPI JSON API over a read-only database user.

| Page | What it shows |
|---|---|
| vLLM history | Every lasting change across 4 sweeps, worst first, with each sweep's runs on a chart |
| Bisect | Each test's runs against the commit's position, the window closing in, and the confirmation |
| Games | Setups compared with 95% ranges, then any capture's frame-time trace with stutters marked |
| Ask | Questions in plain English, answered by Claude Haiku with read-only SQL tools |

The Ask page checks every number in an answer against the tool results it came from and underlines it green or red, so an answer can be audited rather than trusted. It costs under half a cent per question. It also sits a 15-question exam with an answer key checked in code, including three trap questions whose right answer is "the data doesn't show that". It scores 15 of 15. The first run scored 14 of 15 (after fixing two marks my answer key got wrong) and exposed a real bug: the agent had never been told about a table added later, so it said the data wasn't stored. A test now fails if any table goes undescribed. Run it with `PERFHOUND_EVAL=1 uv run pytest tests/test_ask_eval.py -s` (about $0.02).

![vLLM history page](docs/images/history.png)
![Games page](docs/images/games.png)

## How it fits together

```mermaid
flowchart LR
  subgraph GPU["Modal container, NVIDIA A10"]
    V[vLLM server] <-->|localhost| H[perfhound harness]
  end
  H -- each run saved as it ends --> R[(results volume)]
  R -- perfhound pull --> DB[(Postgres)]
  C[Game captures<br/>PresentMon, FrameView, MangoHud] -- perfhound import-capture --> DB
  DB --> S[stats: noise, compare,<br/>change points, bisect]
  S --> CLI[perfhound report]
  S --> API[FastAPI] --> UI[React dashboard]
  API --> ASK[Ask: Claude Haiku,<br/>read-only SQL, number check]
```

The harness runs in the same container as vLLM, so no network delay ends up in the timings. Database writes happen only between runs, never during a measured phase. Every run records the machine's fingerprint, including the GPU's id, because serverless GPUs hand out a different physical card each time.

## Run it

You need Python 3.12 with [uv](https://docs.astral.sh/uv/), PostgreSQL, and Node 20.19 or later.

```sh
createdb perfhound
uv run perfhound migrate

# A study with a known answer, no GPU needed
uv run perfhound synth-games
uv run perfhound report games-synthetic-v1

# The dashboard: API on 127.0.0.1:8765, then the web app on 127.0.0.1:5173
uv run perfhound serve
cd dashboard && npm install && npm run dev
```

Other entry points:

- `perfhound mock-server` starts a fake streaming server with known latencies, and `perfhound bench --url ...` measures any OpenAI-compatible server, so the harness can be tried without a GPU.
- `perfhound import-capture FILES --experiment NAME --setting key=value` stores your own game captures.
- `modal/gpu_bench.py` runs sweeps and bisects on a Modal GPU; its docstring has the commands. Results come back with `perfhound pull`.
- The Ask page and `perfhound ask` need `ANTHROPIC_API_KEY` in the environment or in a git-ignored `.env`.
- The database location defaults to `postgresql:///perfhound` and can be changed with `PERFHOUND_DSN`.

## Tests

```sh
createdb perfhound_test
uv run pytest
```

208 tests, plus the 15-question Ask exam, which runs only when asked. Many of them plant a known answer and check that it comes back out: a slowdown the A/B test must catch, stutters at exact frames, a loading screen of known length, a culprit at a known position. The statistical traps found along the way, such as peeking at results after every round or prompts that share a cached prefix, each have a test that fails if they return.

## Design decisions

The choices that shaped the project, each with the main option it beat:

- **Own load generator** over wrapping NVIDIA AIPerf: every request's raw timings land in my own tables. Checked against AIPerf, the two agree within 0.2% when fed identical prompts.
- **Open-loop load for latency** over closed loop only: with a fixed number of users, a slow server receives fewer requests and its slowdown partly hides itself (coordinated omission).
- **Versions take turns on one GPU** over a card per version: a GPU rented as an "A10" turned out to be one of two chips (an A10 or an A10G) that differ by 4.7% per token, more than many regressions.
- **Raw data kept in PostgreSQL** over summaries or files: percentiles can't be averaged, several workers write at once, and the Ask page needs read-only SQL.
- **Bisect against both ends on the same card** over a fixed cut-off: the change being hunted was 0.7 ms per token, and the two chips behind the "A10" label differ by 1.3 ms.
- **Every AI number checked by code** over trusting the model: an invented number looks exactly like a real one.

## Built with

Python 3.12, NumPy, PostgreSQL (psycopg 3), FastAPI, React with TypeScript, Mantine and ECharts, Modal for GPUs, vLLM, and Claude Haiku for the Ask page.
