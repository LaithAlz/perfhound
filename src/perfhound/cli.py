"""Command line entry point: `perfhound <command>`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from perfhound import db


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(","))


def cmd_migrate(_: argparse.Namespace) -> None:
    with db.connect() as conn:
        applied = db.migrate(conn)
    print(f"applied: {', '.join(applied)}" if applied else "schema up to date")


def cmd_info(_: argparse.Namespace) -> None:
    from perfhound.fingerprint import machine_info, volatile_env

    machine = machine_info()
    print(json.dumps({"machine": machine, "fingerprint": db.stable_hash(machine), "env": volatile_env()}, indent=2))


def _add_bench_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", default="http://127.0.0.1:8080", help="server base URL")
    p.add_argument("--experiment", required=True, help="experiment name (runs are grouped by it)")
    p.add_argument("--model", help="model name to request (default: first from /v1/models)")
    p.add_argument("--subject", help="what is being measured (default: derived from the server)")
    p.add_argument("--mode", choices=("closed", "open"), default="closed")
    p.add_argument("--load", type=_floats, default=(1,),
                   help="comma-separated concurrency levels (closed) or arrival rates per second (open)")
    p.add_argument("--repeats", type=int, default=1, help="repeats per load point (rounds, for ab)")
    p.add_argument("--requests", type=int, default=32, help="measured requests per run")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--input-words", type=int, default=200)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--slo-ttft-ms", type=float)
    p.add_argument("--slo-tpot-ms", type=float)
    p.add_argument("--cooldown-s", type=float, default=0.0)
    p.add_argument("--allow-busy", action="store_true", help="measure even if the machine is busy")
    p.add_argument("--allow-battery", action="store_true", help="measure even on battery power")
    p.add_argument("--allow-low-power", action="store_true", help="measure even in Low Power Mode")
    p.add_argument("--no-soak", action="store_true",
                   help="skip warming up until steady before measuring")
    p.add_argument("--soak-min-min", type=float, default=10.0,
                   help="always warm up at least this long (minutes)")
    p.add_argument("--soak-max-min", type=float, default=25.0,
                   help="longest to wait for the machine to be steady (minutes)")
    p.add_argument("--max-load", type=float,
                   help="busy above this load average (default: number of performance cores)")


def _plan(args: argparse.Namespace, kind: str):
    from perfhound.bench import Plan

    return Plan(
        base_url=args.url.rstrip("/"),
        experiment=args.experiment,
        kind=kind,
        model=args.model,
        subject=args.subject,
        mode=args.mode,
        load_points=args.load,
        repeats=args.repeats,
        requests=args.requests,
        warmup=args.warmup,
        input_words=args.input_words,
        output_tokens=args.output_tokens,
        seed=args.seed,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_tpot_ms=args.slo_tpot_ms,
        cooldown_s=args.cooldown_s,
        allow_busy=args.allow_busy,
        allow_battery=args.allow_battery,
        allow_low_power=args.allow_low_power,
        max_load=args.max_load,
        soak=not args.no_soak,
        soak_min_s=args.soak_min_min * 60,
        soak_max_s=args.soak_max_min * 60,
    )


def cmd_bench(args: argparse.Namespace) -> None:
    from perfhound.bench import execute

    asyncio.run(execute(_plan(args, kind="sweep")))


def cmd_noise(args: argparse.Namespace) -> None:
    from perfhound.bench import execute
    from perfhound.noise import analyze, format_report

    if not args.analyze_only:
        asyncio.run(execute(_plan(args, kind="noise")))
    with db.connect() as conn:
        print(format_report(*analyze(conn, args.experiment)))


def cmd_compare(args: argparse.Namespace) -> None:
    from perfhound.compare import Selector, compare_runs, format_comparison, load_runs

    a_sel, b_sel = Selector.parse(args.a), Selector.parse(args.b)
    with db.connect() as conn:
        a_runs, b_runs = load_runs(conn, a_sel), load_runs(conn, b_sel)
    print(format_comparison(args.a, args.b, compare_runs(a_runs, b_runs)))


def cmd_ab(args: argparse.Namespace) -> None:
    from perfhound.bench import execute_ab
    from perfhound.compare import compare_runs, format_comparison

    if args.until_clear:
        from perfhound.adaptive import run_until_clear

        decision, arms = asyncio.run(run_until_clear(
            _plan(args, kind="ab"), args.b_url.rstrip("/"), args.metric, args.a_subject, args.b_subject))
        c = decision.comparison
        print()
        print(f"DECISION after {decision.rounds} rounds, on {args.metric}: {decision.outcome}  "
              f"({c.change_pct:+.1f}%, could really be {c.low_pct:+.1f}% to {c.high_pct:+.1f}%)")
        print()
        print("All metrics, for information only (they did not decide when to stop):")
        print(format_comparison(f"A {args.url}", f"B {args.b_url}", compare_runs(arms["A"], arms["B"])))
        return

    results = asyncio.run(execute_ab(_plan(args, kind="ab"), args.b_url.rstrip("/"), args.a_subject, args.b_subject))
    for point, arms in results.items():
        print()
        print(f"--- {args.mode}={point:g} ---")
        print(format_comparison(f"A {args.url}", f"B {args.b_url}", compare_runs(arms["A"], arms["B"])))


def cmd_pull(args: argparse.Namespace) -> None:
    from perfhound.store import pull, store_commit_lists

    with db.connect() as conn:
        imported, skipped = pull(args.directory, conn)
        lists = store_commit_lists(args.directory, conn)
    print(f"imported {imported} runs, skipped {skipped} already imported")
    for name in lists:
        print(f"stored the commit list of {name}")


def cmd_fill_commits(args: argparse.Namespace) -> None:
    """For bisects run before D98: ask GitHub for the commit list once and write it into
    the summary file, checking it matches what the bisect searched."""
    import json
    from pathlib import Path

    from perfhound.bisect import commits_between

    for name in args.summaries:
        path = Path(name)
        doc = json.loads(path.read_text())
        if doc.get("commit_list"):
            print(f"{path}: already has its {len(doc['commit_list'])} commits")
            continue
        commits = commits_between(doc["good"], doc["bad"])
        if len(commits) != doc["commits"]:
            raise SystemExit(f"{path}: GitHub lists {len(commits)} commits, the bisect searched {doc['commits']}")
        missing = [c for c, _ in doc["tested"] if c not in commits]
        if missing:
            raise SystemExit(f"{path}: tested commits not in GitHub's list: {missing}")
        doc["commit_list"] = commits
        path.write_text(json.dumps(doc, indent=2))
        print(f"{path}: wrote {len(commits)} commits; every tested commit is in the list")


def cmd_report(args: argparse.Namespace) -> None:
    from perfhound.report import report

    with db.connect() as conn:
        print(report(conn, args.experiment, args.arms.split(",") if args.arms else None, args.metric))


def cmd_import_capture(args: argparse.Namespace) -> None:
    from perfhound.games import import_capture

    settings = dict(pair.split("=", 1) for pair in args.setting)
    with db.connect() as conn:
        for repeat, path in enumerate(args.files):
            run_id, log, m = import_capture(conn, path, args.experiment, args.game, args.app, settings, repeat)
            shown = f", shown {m['display_avg_fps']:.1f} fps ({log.dropped} dropped)" if "display_avg_fps" in m else ""
            low = f", 1% low {m['low1_avg_fps']:.1f} fps" if "low1_avg_fps" in m else ", too few frames for lows"
            print(f"run {run_id}: {path}  {log.tool}, {int(m['frames'])} frames, {m['avg_fps']:.1f} fps{low}, "
                  f"{int(m['stutter_count'])} stutters{shown}")


def cmd_synth_games(args: argparse.Namespace) -> None:
    from pathlib import Path

    from perfhound.synthetic import answer_key, import_study

    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM experiments WHERE name = %s", (args.experiment,)).fetchone():
            raise SystemExit(f"{args.experiment} already exists; pick another name")
        ids = import_study(conn, Path(args.folder) / args.experiment, args.experiment, args.per_driver, args.seed)
    key = answer_key()
    print(f"imported {len(ids)} synthetic captures into {args.experiment} (marked synthetic)")
    print(f"answer key: driver A {key['avg_fps_A']} fps, driver B {key['avg_fps_B']} fps "
          f"({key['avg_fps_change_pct']:+.2f}%), stutters per capture {key['stutters_per_capture']}")


def cmd_ask(args: argparse.Namespace) -> None:
    from perfhound.ask import ask, format_answer

    print(format_answer(ask(args.question)))


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    # This machine only: /api/ask spends money, so it is not offered to the network.
    uvicorn.run("perfhound.api:app", host="127.0.0.1", port=args.port, reload=args.reload)


def cmd_mock(args: argparse.Namespace) -> None:
    from perfhound.mockserver import serve

    print(f"mock server on :{args.port}  ttft={args.ttft_ms}ms itl={args.itl_ms}ms "
          f"slots={args.slots or 'unlimited'} jitter=+/-{args.jitter_pct}%")
    serve(args.port, args.ttft_ms, args.itl_ms, args.slots, args.jitter_pct)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="perfhound")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("migrate", help="create or upgrade the database schema").set_defaults(func=cmd_migrate)
    sub.add_parser("info", help="print this machine's fingerprint and current state").set_defaults(func=cmd_info)

    bench = sub.add_parser("bench", help="run a load sweep and store the results")
    _add_bench_args(bench)
    bench.set_defaults(func=cmd_bench)

    noise = sub.add_parser("noise", help="A/A study: repeat one config, then report noise and MDE")
    _add_bench_args(noise)
    noise.add_argument("--analyze-only", action="store_true", help="skip running, just analyze stored runs")
    noise.set_defaults(func=cmd_noise)

    comp = sub.add_parser("compare", help="is group B really different from group A, or just noise?")
    comp.add_argument("--a", required=True, help="runs for A, e.g. aa-mac-v1@1[:8]")
    comp.add_argument("--b", required=True, help="runs for B, e.g. aa-mac-v1@1[8:]")
    comp.set_defaults(func=cmd_compare)

    ab = sub.add_parser("ab", help="measure two servers taking turns (coin flip per round), then compare")
    _add_bench_args(ab)
    ab.add_argument("--b-url", required=True, help="server B base URL (--url is server A)")
    ab.add_argument("--a-subject", help="label for A (default: derived from the server)")
    ab.add_argument("--b-subject", help="label for B (default: derived from the server)")
    ab.add_argument("--until-clear", action="store_true",
                    help="stop early once the answer is clear (peeks at rounds 3, 6, 12, 24; ignores --repeats)")
    ab.add_argument("--metric", default="output_tok_s",
                    help="with --until-clear: the one number that decides when to stop")
    ab.set_defaults(func=cmd_ab)

    pull_p = sub.add_parser("pull", help="import run files (e.g. downloaded from Modal) into the database")
    pull_p.add_argument("directory", help="folder of run .json files (searched recursively)")
    pull_p.set_defaults(func=cmd_pull)

    fill = sub.add_parser("fill-commits", help="add the searched commit list to old bisect summaries (from GitHub)")
    fill.add_argument("summaries", nargs="+", help="bisect summary files, e.g. data/modal/bisect-fix-v1-bisect.json")
    fill.set_defaults(func=cmd_fill_commits)

    rep = sub.add_parser("report", help="report on a finished sweep, A/B, bisect or game study, from the stored runs")
    rep.add_argument("experiment", help="e.g. sweep-zoom2-v1, ab-async-0.14-v1, bisect-fix-v1")
    rep.add_argument("--arms", help="sweep/A/B: arms in this order (default: by version); game: setups, the first is the baseline")
    rep.add_argument("--metric", help="sweep/A/B/game: the measure listed first; bisect: the measure that judged it")
    rep.set_defaults(func=cmd_report)

    cap = sub.add_parser("import-capture", help="store game capture CSVs (PresentMon, FrameView, MangoHud)")
    cap.add_argument("files", nargs="+", help="capture files; several = repeats of the same test")
    cap.add_argument("--experiment", required=True, help="e.g. games-sample-v1")
    cap.add_argument("--game", help="the game's name (default: the application named in the file)")
    cap.add_argument("--app", help="when a file holds several applications, the one to read")
    cap.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE",
                     help="a chosen setting, e.g. --setting preset=high (repeatable)")
    cap.set_defaults(func=cmd_import_capture)

    synth = sub.add_parser("synth-games", help="make a synthetic game study with a known answer (marked synthetic)")
    synth.add_argument("--experiment", default="games-synthetic-v1")
    synth.add_argument("--folder", default="data/synthetic", help="where the generated CSV files are written")
    synth.add_argument("--per-driver", type=int, default=5)
    synth.add_argument("--seed", type=int, default=0)
    synth.set_defaults(func=cmd_synth_games)

    ask_p = sub.add_parser("ask", help="ask a question about the stored results in plain English (Claude Haiku)")
    ask_p.add_argument("question")
    ask_p.set_defaults(func=cmd_ask)

    serve = sub.add_parser("serve", help="the JSON API behind the dashboard, on 127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)  # 8000 is often taken by other dev servers
    serve.add_argument("--reload", action="store_true", help="restart when the code changes (development)")
    serve.set_defaults(func=cmd_serve)

    mock = sub.add_parser("mock-server", help="fake streaming server with known latencies")
    mock.add_argument("--port", type=int, default=8099)
    mock.add_argument("--ttft-ms", type=float, default=50.0)
    mock.add_argument("--itl-ms", type=float, default=10.0)
    mock.add_argument("--slots", type=int, default=0, help="max concurrent requests (0 = unlimited)")
    mock.add_argument("--jitter-pct", type=float, default=0.0, help="each delay varies randomly by +/- this percent")
    mock.set_defaults(func=cmd_mock)

    args = parser.parse_args(argv)
    from perfhound.bench import BusyMachineError

    try:
        args.func(args)
    except BusyMachineError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
