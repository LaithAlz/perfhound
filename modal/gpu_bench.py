"""Run perfhound against vLLM on a Modal GPU. Results land in Modal storage, then `perfhound pull`.

    MODAL_PROFILE=allaithalzoubi2 uv run --with modal modal run modal/gpu_bench.py --experiment gpu-smoke-1
    MODAL_PROFILE=allaithalzoubi2 uv run --with modal modal volume get perfhound-results gpu-smoke-1 data/modal
    uv run perfhound pull data/modal/gpu-smoke-1

perfhound runs in the same container as vLLM and talks to it over localhost, so no
internet delay ends up in the timings. Each run is written to the results volume and
committed the moment it ends (D54), so nothing is lost if the laptop disconnects.
For long studies, add --detach after `modal run` so closing the laptop doesn't stop it.
"""

import subprocess

import modal

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
VLLM_VERSION = "0.35.0"
PORT = 8000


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
    timeout=20 * 60,  # hard cap: Modal kills it after this, so billing can't run away
    volumes={"/results": results, "/root/.cache/huggingface": hf_cache},
)
def bench(experiment: str, load: str, repeats: int, requests: int, soak: bool) -> list[str]:
    import asyncio
    import os
    import time
    import urllib.request

    from perfhound.bench import Plan, execute
    from perfhound.store import FileStore

    server = subprocess.Popen(["vllm", "serve", MODEL, "--port", str(PORT), "--max-model-len", "4096"])
    try:
        deadline = time.monotonic() + 10 * 60
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("vLLM did not start")
                time.sleep(2)
        hf_cache.commit()

        plan = Plan(
            base_url=f"http://127.0.0.1:{PORT}",
            experiment=experiment,
            subject=f"vllm@{VLLM_VERSION}",  # vLLM's /version doesn't say "vllm", so name it here
            load_points=tuple(float(x) for x in load.split(",")),
            repeats=repeats,
            requests=requests,
            warmup=4,
            slo_ttft_ms=500,
            slo_tpot_ms=30,
            soak=soak,  # warm up until the GPU temperature stops climbing (D51)
        )
        folder = f"/results/{experiment}"
        asyncio.run(execute(plan, store=FileStore(folder, after_save=results.commit)))
        return sorted(os.listdir(folder))
    finally:
        server.terminate()


@app.local_entrypoint()
def main(experiment: str, load: str = "1,4", repeats: int = 2, requests: int = 32, soak: bool = True):
    files = bench.remote(experiment, load, repeats, requests, soak)
    print(f"\n{len(files)} run files saved in Modal volume perfhound-results/{experiment}")
