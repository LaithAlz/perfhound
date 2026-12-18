"""A synthetic game study with a known answer (D101), so the games page can be seen working.

Built from the scripted fake captures (D78): one made-up game on two "drivers", several
captures each, taking turns A, B, A, B... Every capture has a loading screen and a warm-up
before gameplay, so auto-trim has something to cut. Driver B is set 5% slower per frame
and stutters more; each capture also gets its own small wobble (about 0.8%), like real
captures that never land on exactly the same number twice.

The captures are written as FrameView-style CSV files and imported through the same path
as real ones (games.import_capture), so the whole pipeline is exercised. The study is
marked synthetic in the database, with its answer key, and the dashboard shows a badge.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from psycopg.types.json import Jsonb

from perfhound.framegen import Loading, Scene, Stutter, WarmUp, generate
from perfhound.games import import_capture

GAME = "Synthetic Racer"
SCENE_MS = {"A": 10.0, "B": 10.5}  # driver B: 5% slower per frame (100 fps -> about 95.2)
STUTTERS = {"A": 1, "B": 4}  # per capture, about one minute of gameplay
GAMEPLAY_FRAMES = 6_000
CAPTURE_WOBBLE = 0.008  # each capture's own level, as real repeats differ a little


def answer_key() -> dict:
    a, b = 1000 / SCENE_MS["A"], 1000 / SCENE_MS["B"]
    return {"avg_fps_A": round(a, 1), "avg_fps_B": round(b, 1), "avg_fps_change_pct": round((b - a) / a * 100, 2),
            "stutters_per_capture": STUTTERS, "captures_per_driver": None}


def write_captures(folder: Path, per_driver: int = 5, seed: int = 0) -> list[tuple[Path, str]]:
    """Write the CSV files, alternating drivers. Returns (file, driver) in capture order."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    first = time.time() - 90 * per_driver * 2
    out = []
    for i in range(per_driver * 2):
        driver = "AB"[i % 2]
        loading = int(rng.integers(200, 400))
        warm = 300
        ms = SCENE_MS[driver] * (1 + rng.normal(0, CAPTURE_WOBBLE))
        start = loading + warm
        at = sorted(rng.choice(np.arange(start + 50, start + GAMEPLAY_FRAMES - 50), STUTTERS[driver], replace=False))
        cap = generate(
            [Loading(loading), WarmUp(warm, 16.0, ms), Scene(GAMEPLAY_FRAMES, ms)],
            [Stutter(int(a), float(rng.uniform(35, 60))) for a in at],
            seed=int(rng.integers(1 << 31)),
        )
        path = folder / f"synthetic-racer-driver{driver}-{i // 2 + 1}.csv"
        lines = ["Application,GPU,CPU,Dropped,MsBetweenPresents,MsBetweenDisplayChange"]
        lines += [f"{GAME},Synthetic GPU,Synthetic CPU,0,{float(f)!r},{float(f)!r}" for f in cap.frame_ms]
        path.write_text("\n".join(lines) + "\n")
        # One capture every 90 s, in order: the import dates each capture by its file's time.
        os.utime(path, (first + 90 * i, first + 90 * i))
        out.append((path, driver))
    return out


def import_study(conn, folder: Path, experiment: str = "games-synthetic-v1", per_driver: int = 5,
                 seed: int = 0) -> list[int]:
    """Write and import the synthetic study; mark it synthetic with its answer key."""
    run_ids = [import_capture(conn, path, experiment, game=GAME, settings={"driver": driver}, repeat=i // 2)[0]
               for i, (path, driver) in enumerate(write_captures(folder, per_driver, seed))]
    key = answer_key() | {"captures_per_driver": per_driver}
    conn.execute("UPDATE experiments SET info = info || %s WHERE name = %s",
                 (Jsonb({"synthetic": True, "answer_key": key}), experiment))
    conn.commit()
    return run_ids
