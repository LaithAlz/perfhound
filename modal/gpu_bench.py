"""Run perfhound against vLLM on a Modal GPU. Results land in Modal storage, then `perfhound pull`.

Short test, laptop stays connected (it waits and prints the result):
    MODAL_PROFILE=allaithalzoubi2 uv run --with modal modal run modal/gpu_bench.py --experiment gpu-smoke-1

Real study, laptop may disconnect (deploy once per code change, then launch and walk away):
    MODAL_PROFILE=allaithalzoubi2 uv run --with modal modal deploy modal/gpu_bench.py
    MODAL_PROFILE=allaithalzoubi2 uv run --with modal python modal/gpu_bench.py launch aa-a10-v2 --cards 3 ...

Then collect:
    MODAL_PROFILE=allaithalzoubi2 uv run --with modal modal volume get perfhound-results <name> data/modal
    uv run perfhound pull data/modal

Why deploy: `modal run --detach` did NOT keep a 3-card study alive when the laptop lost
its connection (aa-a10-v1 died after 3 minutes). With --detach, Modal keeps only the last
function call alive once the laptop is gone. A deployed app lives on Modal independently
of the laptop; calls spawned against it run to the end (or the timeout) no matter what.
An idle deployed app costs nothing: it has no containers until called.

perfhound runs in the same container as vLLM and talks to it over localhost, so no
internet delay ends up in the timings. Each run is written to the results volume and
committed the moment it ends (D54), so nothing is lost if the laptop disconnects.
For long studies, add --detach after `modal run` so closing the laptop doesn't stop it.
"""

import subprocess

import modal

# Llama 3.1 8B (D5): the classic benchmark reference, and big enough that the GPU,
# not the host's CPU, does most of the work. 16 GB in 16-bit; the A10 has 24 GB.
# Gated: needs Meta's license accepted on Hugging Face and the Modal secret
# "huggingface-secret" holding HF_TOKEN (created in the Modal dashboard, never in code).
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
VLLM_VERSION = "0.35.0"
PORT = 8000
AIPERF_VERSION = "0.14.0"


def _git(*args: str) -> str:
    # Modal imports this file twice: on the laptop (to build and launch) and again inside
    # the container (to find the function). The container has no git, so this must not
    # crash there. Smoke test 1 crashed here 12 times in a row before being stopped.
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


image = (
    modal.Image.debian_slim(python_version="3.12")
    # vLLM pinned: the version being measured must never change by accident.
    # 0.35.0 is what an unpinned install picked on 2026-12-11.
    .pip_install(f"vllm=={VLLM_VERSION}", "aiohttp>=3.10", "numpy>=2.0", "psycopg[binary]>=3.2")
    # NVIDIA's AIPerf, only for cross-checking perfhound (D3). Its own virtualenv, so its
    # libraries can't clash with vLLM's. Pinned like everything else we measure with.
    .run_commands(f"python -m venv /opt/aiperf && /opt/aiperf/bin/pip install aiperf=={AIPERF_VERSION}")
    # Which perfhound code produced these runs (there's no git checkout in the container).
    .env({"PERFHOUND_GIT_SHA": _git("rev-parse", "--short", "HEAD"),
          "PERFHOUND_GIT_DIRTY": "1" if _git("status", "--porcelain") else "0"})
    .add_local_python_source("perfhound")
)

results = modal.Volume.from_name("perfhound-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("perfhound-hf-cache", create_if_missing=True)  # download the model once

app = modal.App("perfhound-gpu-bench", image=image)


@app.function(
    gpu="A10",
    timeout=90 * 60,  # hard cap: Modal kills it after this, so billing can't run away
    volumes={"/results": results, "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],  # HF_TOKEN, to download the gated model
)
def bench(experiment: str, load: str, repeats: int, requests: int, soak: bool, kind: str) -> list[str]:
    import asyncio
    import os
    import time
    import urllib.request

    from perfhound.bench import execute
    from perfhound.store import FileStore

    server = _start_vllm()
    try:
        plan = _plan(experiment, kind, tuple(float(x) for x in load.split(",")), repeats, requests, soak)
        folder = f"/results/{experiment}"
        asyncio.run(execute(plan, store=FileStore(folder, after_save=results.commit)))
        return sorted(os.listdir(folder))
    finally:
        server.terminate()


def _start_vllm() -> subprocess.Popen:
    import time
    import urllib.request

    server = subprocess.Popen(["vllm", "serve", MODEL, "--port", str(PORT), "--max-model-len", "4096"])
    deadline = time.monotonic() + 20 * 60  # first start downloads 16 GB of model
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except OSError:
            if server.poll() is not None or time.monotonic() > deadline:
                server.terminate()
                raise RuntimeError("vLLM did not start")
            time.sleep(2)
    hf_cache.commit()
    return server


def _plan(experiment, kind, load_points, repeats, requests, soak):
    from perfhound.bench import Plan

    return Plan(
        base_url=f"http://127.0.0.1:{PORT}",
        experiment=experiment,
        kind=kind,
        subject=f"vllm@{VLLM_VERSION}",  # vLLM's /version doesn't say "vllm", so name it here
        load_points=load_points,
        repeats=repeats,
        requests=requests,
        warmup=4,
        slo_ttft_ms=500,
        slo_tpot_ms=30,
        soak=soak,  # warm up until the GPU temperature stops climbing (D51)
        soak_max_s=10 * 60,  # must end well inside the function's 90-minute timeout
    )


@app.function(
    gpu="A10",
    timeout=60 * 60,
    volumes={"/results": results, "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def crosscheck(experiment: str, rounds: int = 3, requests: int = 32) -> list[str]:
    """Is perfhound measuring correctly? Compare it with NVIDIA's AIPerf (D3).

    Same container, same vLLM, same card, and the same prompts: AIPerf reads the exact
    prompts perfhound's generator makes (same body text; a fresh unique start per run,
    as perfhound does, so no run can hit the cache), in order, each used once. Same
    request settings too: 128 output tokens with ignore_eos, temperature 0.

    After warming up, the tools take turns: each round, at 1 and at 4 users, a coin flip
    decides which goes first (so neither always gets the earlier, cooler slot).

    v1 (crosscheck-llama-v1) let AIPerf make its own prompts: they came out 34 tokens
    longer, 4 were reused (cache hits) and no temperature was sent, so time to first
    token could not be compared. That is why the prompts are shared now.

    perfhound runs go to /results/<experiment> as usual; AIPerf's exports and the prompt
    file it used go to /results/<experiment>-aiperf/r<round>-c<users>/.
    """
    import asyncio
    import json
    import os
    import random
    import secrets

    from perfhound.bench import execute
    from perfhound.harness.prompts import make_prompts

    from perfhound.store import FileStore

    server = _start_vllm()
    try:
        store = FileStore(f"/results/{experiment}", after_save=results.commit)
        # Warm up (temperature rule) with perfhound's own soak.
        asyncio.run(execute(_plan(experiment, "crosscheck", (4.0,), 0, requests, True), store=store))

        coin = random.Random(0)
        for rnd in range(1, rounds + 1):
            for users in (1, 4):
                order = ["perfhound", "aiperf"] if coin.random() < 0.5 else ["aiperf", "perfhound"]
                for tool in order:
                    print(f"round {rnd}, {users} users: {tool}")
                    plan = _plan(experiment, "crosscheck", (float(users),), 1, requests, False)
                    if tool == "perfhound":
                        asyncio.run(execute(plan, store=store))
                        continue
                    out = f"/results/{experiment}-aiperf/r{rnd}-c{users}"
                    os.makedirs(out, exist_ok=True)
                    prompts = make_prompts(plan.warmup + plan.requests, plan.input_words,
                                           seed=plan.seed, nonce_seed=secrets.randbits(64))
                    prompt_file = f"{out}/prompts.jsonl"
                    with open(prompt_file, "w") as f:
                        f.writelines(json.dumps({"text": p}) + "\n" for p in prompts)
                    subprocess.run([
                        "/opt/aiperf/bin/aiperf", "profile",
                        "--model", MODEL, "--tokenizer", MODEL,
                        "--url", f"http://127.0.0.1:{PORT}", "--endpoint-type", "chat", "--streaming",
                        "--concurrency", str(users),
                        "--request-count", str(plan.requests), "--warmup-request-count", str(plan.warmup),
                        "--input-file", prompt_file, "--custom-dataset-type", "single_turn",
                        "--dataset-sampling-strategy", "sequential",  # in order, each prompt once
                        "--osl", str(plan.output_tokens), "--osl-stddev", "0",
                        "--extra-inputs", "ignore_eos:true", "temperature:0",
                        "--artifact-dir", out,
                    ], check=True)
                    results.commit()
        return sorted(os.listdir(f"/results/{experiment}-aiperf"))
    finally:
        server.terminate()


@app.local_entrypoint()
def main(experiment: str, load: str = "1,4", repeats: int = 2, requests: int = 32, soak: bool = True,
         kind: str = "sweep", cards: int = 1):
    # cards > 1: the same study in that many containers at once, each on its own GPU,
    # to measure how much two "identical" A10s differ. Each gets its own experiment name,
    # so the noise report works per card and `perfhound compare` works card vs card.
    names = [experiment] if cards == 1 else [f"{experiment}-card{i + 1}" for i in range(cards)]
    args = [(name, load, repeats, requests, soak, kind) for name in names]
    for name, files in zip(names, bench.starmap(args)):
        print(f"{len(files)} run files saved in Modal volume perfhound-results/{name}")


def _launch(argv: list[str]) -> None:
    """Spawn study calls on the DEPLOYED app and return immediately (laptop can disconnect)."""
    import argparse

    p = argparse.ArgumentParser(prog="gpu_bench.py launch")
    p.add_argument("experiment")
    p.add_argument("--cards", type=int, default=1)
    p.add_argument("--load", default="1,4")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--kind", default="noise")
    p.add_argument("--no-soak", action="store_true")
    p.add_argument("--crosscheck", action="store_true", help="perfhound vs AIPerf on one card instead")
    a = p.parse_args(argv)
    if a.crosscheck:
        call = modal.Function.from_name("perfhound-gpu-bench", "crosscheck").spawn(a.experiment, 3, a.requests)
        print(f"started crosscheck {a.experiment}: call {call.object_id}")
        return
    deployed = modal.Function.from_name("perfhound-gpu-bench", "bench")
    names = [a.experiment] if a.cards == 1 else [f"{a.experiment}-card{i + 1}" for i in range(a.cards)]
    for name in names:
        call = deployed.spawn(name, a.load, a.repeats, a.requests, not a.no_soak, a.kind)
        print(f"started {name}: call {call.object_id}")
    print("Safe to close the laptop. Results appear in volume perfhound-results as each run ends.")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["launch"]:
        _launch(sys.argv[2:])
    else:
        print(__doc__)
