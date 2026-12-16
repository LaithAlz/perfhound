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
"""

import os
import signal
import subprocess
import time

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

# A/B and sweeps between vLLM versions on ONE card (D60, D62): every version gets its own
# environment in /opt/vllm-<version>, so their libraries can't clash, and the versions
# are started and stopped in turn on the same GPU. Add a version here, then redeploy.
# Coarse sweep (D62): about every 4 months over the last year, plus the latest two.
# Zoom 1 (D64): every minor release from 0.13.0 to 0.20.0; it put the speed-up and
# the slower first token in 0.14.0 (async scheduling, D65). 0.15 to 0.19 and 0.34 are
# measured, so they are out of the image again (each version adds several GB); 0.14.0
# stays as Week 5's known answer.
# Zoom 2 (D66): every minor release from 0.20.0 to 0.27.0, to find where the first-token
# penalty went away while the speed-up stayed.
AB_VERSIONS = ("0.13.0", "0.14.0", "0.20.0", "0.21.0", "0.22.0", "0.23.0", "0.24.0", "0.25.0",
               "0.26.0", "0.27.0", "0.35.0")

# Based on NVIDIA's CUDA development image, which has the CUDA compiler (nvcc) and
# headers (D63). Some versions build GPU code on the spot when first used: 0.27.0 builds
# FlashInfer's sampling code at startup, and on a slim image without nvcc it crashes.
# Real servers usually have the full toolkit, so this is the normal setup, not a special
# one. CUDA 13.0 matches the PyTorch of every version here but 0.13.0 (12.8), which
# never compiled anything in our runs. versions_report() lists each version's PyTorch.
ab_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential")  # the C++ compiler nvcc works with
    .run_commands("nvcc --version && g++ --version")  # fail the build, not a GPU run, if missing
    .pip_install("uv", "aiohttp>=3.10", "numpy>=2.0", "psycopg[binary]>=3.2")
    .run_commands(*[
        f"uv venv --python 3.12 /opt/vllm-{v} && uv pip install --python /opt/vllm-{v}/bin/python vllm=={v}"
        for v in AB_VERSIONS
    ])
    # Where the CUDA toolkit is. Without it FlashInfer guesses from the first nvcc on
    # PATH, finds the partial copy pip puts in each version's bin folder, and its
    # compiler and headers don't match (D63).
    .env({"CUDA_HOME": "/usr/local/cuda"})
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


def _start_vllm(vllm_bin: str = "vllm", log_path: str | None = None,
                extra_args: list[str] = ()) -> subprocess.Popen:
    import urllib.request

    # start_new_session: the server and the helper processes it starts form their own
    # group, so _stop_vllm can stop all of them at once.
    # log_path: keep everything the server prints. At startup vLLM prints the value of
    # every setting, including the ones it chose itself (its defaults), so two versions'
    # logs show whether a difference could be a changed default rather than changed code.
    log = open(log_path, "w") if log_path else None
    # Run it as if its environment were activated: its own bin folder first on PATH. Tools
    # it calls by name then come from the same version: 0.27.0 builds FlashInfer code at
    # startup and runs "ninja", which pip put next to vllm, not on the system PATH (D63).
    env = os.environ.copy()
    bin_dir = os.path.dirname(vllm_bin)
    if bin_dir:
        env |= {"PATH": f"{bin_dir}:{env.get('PATH', '')}", "VIRTUAL_ENV": os.path.dirname(bin_dir)}
    server = subprocess.Popen([vllm_bin, "serve", MODEL, "--port", str(PORT), "--max-model-len", "4096",
                               *extra_args],
                              start_new_session=True, stdout=log, stderr=subprocess.STDOUT if log else None, env=env)
    deadline = time.monotonic() + 20 * 60  # first start downloads 16 GB of model
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except OSError:
            if server.poll() is not None or time.monotonic() > deadline:
                # Keep the evidence: why it stopped (exit code, or still running at the
                # deadline) and the end of what it printed. sweep-coarse-v1 failed with
                # only "vLLM did not start" and a log cut off before the real error.
                why = (f"exited with code {server.returncode}" if server.returncode is not None
                       else "not ready after 20 minutes")
                server.terminate()
                tail = ""
                if log is not None:
                    log.flush()
                    with open(log_path) as f:
                        tail = "".join(f.readlines()[-40:])
                    results.commit()  # so the full log survives this function failing
                raise RuntimeError(f"vLLM did not start ({why}). Last lines of its log:\n{tail}")
            time.sleep(2)
    hf_cache.commit()
    return server


def _gpu_memory_used_mib() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return float(out.split()[0])


def _stop_vllm(server: subprocess.Popen, empty_mib: float = 1024, timeout_s: float = 120) -> float:
    """Stop the server and wait until the GPU's memory is actually free. Returns seconds taken.

    vLLM runs helper processes. If one outlived the server it would keep ~20 GB of GPU
    memory, and the next version would fail to load (or, worse, load with less memory
    and run slower). So: stop the whole process group, then check the memory itself.
    """
    start = time.monotonic()
    try:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()
    except ProcessLookupError:
        pass  # already gone
    while _gpu_memory_used_mib() > empty_mib:
        if time.monotonic() - start > timeout_s:
            raise RuntimeError(f"GPU memory still {_gpu_memory_used_mib():.0f} MiB after stopping vLLM")
        time.sleep(1)
    return time.monotonic() - start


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


def _split_spec(spec: str) -> tuple[str, list[str]]:
    """An arm is a vLLM version, optionally with flags: "0.14.0 --no-async-scheduling".

    Flags are for diagnosis (D65): turning one setting off on the same version shows
    whether that setting explains a change. Detection runs use no flags (D61).
    """
    import shlex

    version, *flags = shlex.split(spec)
    return version, flags


def _switcher(experiment: str, versions: dict[str, str]):
    """switch(arm) for perfhound's taking-turns code, plus the list holding the running server.

    switch stops whichever version is running (waiting until the GPU's memory is really
    free), starts versions[arm], saves its log, and returns the URL and what the log says
    about the start. The caller stops running[0] at the end, whatever happens.
    """
    for spec in versions.values():
        v = _split_spec(spec)[0]
        if v not in AB_VERSIONS:
            raise ValueError(f"vLLM {v} isn't in this image; add it to AB_VERSIONS and redeploy")
    running: list[subprocess.Popen] = []
    logs = f"/results/{experiment}-logs"
    os.makedirs(logs, exist_ok=True)

    def switch(arm: str) -> tuple[str, dict]:
        from perfhound.vllm_log import parse_startup

        if running:
            _stop_vllm(running.pop())
        # One log per server start, numbered in order: 01-A-0.34.0.log (A/B), 02-0.20.0.log (sweep), ...
        n = len(os.listdir(logs)) + 1
        version, flags = _split_spec(versions[arm])
        name = versions[arm] if arm == versions[arm] else f"{arm}-{versions[arm]}"
        log_path = f"{logs}/{n:02d}-{name.replace(' ', '_')}.log"
        t0 = time.monotonic()
        running.append(_start_vllm(f"/opt/vllm-{version}/bin/vllm", log_path=log_path, extra_args=flags))
        ready_s = time.monotonic() - t0
        results.commit()
        # Startup timings and choices, saved by perfhound as a "startup" run (D61).
        with open(log_path) as f:
            startup = parse_startup(f.read())
        startup["facts"] = startup.get("facts", {}) | {"vllm_flags": " ".join(flags)}
        return f"http://127.0.0.1:{PORT}", startup | {"ready_s": ready_s, "log": os.path.basename(log_path)}

    return switch, running


@app.function(
    image=ab_image,
    gpu="A10",
    timeout=4 * 60 * 60,
    volumes={"/results": results, "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def sweep(experiment: str, versions: list[str], passes: int, requests: int, load: str, soak: bool) -> list[str]:
    """Several vLLM versions taking turns on this one card (Week 4, D62).

    Each pass loads every version once, in a fresh shuffled order, and measures it at
    every load point. 5 versions x 3 passes at 1 and 4 users is about 70 minutes.
    """
    import asyncio

    from perfhound.bench import execute_sweep
    from perfhound.store import FileStore

    switch, running = _switcher(experiment, {v: v for v in versions})
    plan = _plan(experiment, "sweep", tuple(float(x) for x in load.split(",")), passes, requests, soak)
    folder = f"/results/{experiment}"
    try:
        asyncio.run(execute_sweep(plan, list(versions), switch, {v: f"vllm@{v}" for v in versions},
                                  store=FileStore(folder, after_save=results.commit)))
    finally:
        if running:
            _stop_vllm(running.pop())
    return sorted(os.listdir(folder))


@app.function(
    image=ab_image,
    gpu="A10",
    timeout=2 * 60 * 60,  # 6 rounds of 1 and 4 users with reloads is about an hour
    volumes={"/results": results, "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def ab(experiment: str, version_a: str, version_b: str, rounds: int, requests: int, load: str,
       soak: bool) -> list[str]:
    """Version A vs version B, taking turns on this one card (D60).

    Everything in this call runs on the one GPU Modal attached to it. switch() stops
    whichever version is running (waiting until the GPU's memory is really free) and
    starts the other; perfhound calls it before every block of runs. A/A (the same
    version twice) measures how much noise the taking-turns setup itself adds.
    """
    import asyncio

    from perfhound.bench import execute_ab
    from perfhound.store import FileStore

    versions = {"A": version_a, "B": version_b}
    switch, running = _switcher(experiment, versions)
    plan = _plan(experiment, "ab", tuple(float(x) for x in load.split(",")), rounds, requests, soak)
    folder = f"/results/{experiment}"
    try:
        asyncio.run(execute_ab(plan, None, f"vllm@{version_a}", f"vllm@{version_b}",
                               store=FileStore(folder, after_save=results.commit), switch=switch))
    finally:
        if running:
            _stop_vllm(running.pop())
    return sorted(os.listdir(folder))


@app.function(
    image=ab_image,
    gpu="A10",
    timeout=30 * 60,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def swap_smoke(version: str = AB_VERSIONS[0], cycles: int = 3) -> list[dict]:
    """Chunk 1 check: can we start and stop a vLLM version repeatedly on one card?

    Each cycle: start, time how long it takes to be ready, note GPU memory in use,
    stop, time how long until the memory is free. The GPU's serial number is read
    each cycle to show it never changes inside one call. Temperature is read before
    loading and once ready, to see how much the card cools during a swap.
    """
    from perfhound.bench import _gpu_temp_clock

    out = []
    for cycle in range(1, cycles + 1):
        uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
        temp_before = _gpu_temp_clock()
        t0 = time.monotonic()
        server = _start_vllm(f"/opt/vllm-{version}/bin/vllm")
        ready_s = time.monotonic() - t0
        temp_ready = _gpu_temp_clock()
        loaded_mib = _gpu_memory_used_mib()
        freed_s = _stop_vllm(server)
        row = {"cycle": cycle, "gpu": uuid[-12:], "ready_s": round(ready_s, 1), "loaded_mib": loaded_mib,
               "freed_s": round(freed_s, 1), "after_mib": _gpu_memory_used_mib(),
               "temp_before_c": temp_before and temp_before[0], "temp_ready_c": temp_ready and temp_ready[0]}
        print(row)
        out.append(row)
    return out


def _install_commit(commit: str) -> str | None:
    """Install one commit's vLLM from its prebuilt package (D68), in a folder of its own.

    Returns the path to its vllm program, or None when the commit has no package.
    Installed at bisect time, not baked into the image: nobody knows in advance which
    commits a bisect will visit. uv keeps downloads in its cache, so PyTorch (several GB)
    is downloaded once per PyTorch version, not once per commit.
    """
    import urllib.error
    import urllib.request

    from perfhound.bisect import WHEELS, wheel_url

    try:
        page = urllib.request.urlopen(f"{WHEELS}/{commit}/vllm/", timeout=60).read().decode()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    url = wheel_url(page, commit)
    if url is None:
        return None
    venv = f"/opt/bisect/vllm-{commit[:9]}"
    done = subprocess.run(f"uv venv --python 3.12 {venv} && uv pip install --python {venv}/bin/python '{url}'",
                          shell=True, capture_output=True, text=True)
    if done.returncode != 0:  # treated like a server that won't start: this commit is untestable
        raise RuntimeError(f"installing {commit[:9]} failed: {done.stderr.strip()[-2000:]}")
    return f"{venv}/bin/vllm"


def _commit_switcher(experiment: str):
    """Like _switcher, but for single commits: install the commit's package, then start it.

    Returns None for a commit with no package. The previous commit's folder is deleted
    once its server is stopped, so a long bisect doesn't fill the disk.
    """
    import shutil

    running: list[subprocess.Popen] = []
    installed: list[str] = []
    logs = f"/results/{experiment}-logs"
    os.makedirs(logs, exist_ok=True)

    def switch(commit: str):
        from perfhound.vllm_log import parse_startup

        if running:
            _stop_vllm(running.pop())
        while installed:
            shutil.rmtree(installed.pop(), ignore_errors=True)
        t0 = time.monotonic()
        vllm_bin = _install_commit(commit)
        install_s = time.monotonic() - t0
        if vllm_bin is None:
            return None
        installed.append(os.path.dirname(os.path.dirname(vllm_bin)))
        n = len(os.listdir(logs)) + 1
        log_path = f"{logs}/{n:02d}-{commit[:9]}.log"
        t0 = time.monotonic()
        running.append(_start_vllm(vllm_bin, log_path=log_path))
        ready_s = time.monotonic() - t0
        results.commit()
        with open(log_path) as f:
            startup = parse_startup(f.read())
        startup["facts"] = startup.get("facts", {}) | {"commit": commit, "install_s": round(install_s, 1)}
        return f"http://127.0.0.1:{PORT}", startup | {"ready_s": ready_s, "log": os.path.basename(log_path)}

    return switch, running


@app.function(
    image=ab_image,
    gpu="A10",
    timeout=4 * 60 * 60,
    volumes={"/results": results, "/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def bisect_vllm(experiment: str, commits: list[str], requests: int, soak: bool, load: float = 1.0,
                metric: str = "tpot_mean_ms", end_runs: int = 3) -> dict:
    """Find the commit where `metric` changed, the whole search on this one card (D67 to D72).

    The loop runs here, not on the laptop (D72): one container is one card for its whole
    life, and the laptop can close. Every run is saved as it ends; the answer is also
    written to /results/<experiment>-bisect.json.
    """
    import json

    from perfhound.bench import execute_bisect
    from perfhound.store import FileStore

    switch, running = _commit_switcher(experiment)
    plan = _plan(experiment, "bisect", (load,), 1, requests, soak)
    try:
        result = execute_bisect(plan, commits, switch, metric, end_runs,
                                store=FileStore(f"/results/{experiment}", after_save=results.commit))
    finally:
        if running:
            _stop_vllm(running.pop())
    summary = {"culprits": result.culprits, "tested": result.tested, "ends": result.ends,
               "metric": metric, "load": load, "commits": len(commits),
               "good": commits[0], "bad": commits[-1]}
    with open(f"/results/{experiment}-bisect.json", "w") as f:
        json.dump(summary, f, indent=2)
    results.commit()
    return summary


@app.function(image=ab_image, timeout=10 * 60)
def versions_report() -> dict[str, str]:
    """What each installed vLLM version runs on: PyTorch, the CUDA it was built for, FlashInfer.

    No GPU needed. Used to pick a CUDA compiler that matches every version (D63).
    """
    code = ("import torch, importlib.metadata as m\n"
            "try: fi = m.version('flashinfer-python')\n"
            "except m.PackageNotFoundError: fi = 'none'\n"
            "print(f'torch {torch.__version__}, CUDA {torch.version.cuda}, flashinfer {fi}')")
    out = {}
    for v in AB_VERSIONS:
        r = subprocess.run([f"/opt/vllm-{v}/bin/python", "-c", code], capture_output=True, text=True)
        out[v] = r.stdout.strip() or r.stderr.strip()[-300:]
        print(v, out[v])
    return out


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


def _commits_between(good: str, bad: str) -> list[str]:
    """[good, every commit after it on the way to bad, oldest first], from GitHub (via gh)."""
    import json

    out = subprocess.run(["gh", "api", "--paginate", f"repos/vllm-project/vllm/compare/{good}...{bad}?per_page=100",
                          "-q", ".commits[].sha"], capture_output=True, text=True, check=True).stdout.split()
    full_good = json.loads(subprocess.run(["gh", "api", f"repos/vllm-project/vllm/commits/{good}"],
                                          capture_output=True, text=True, check=True).stdout)["sha"]
    if not out or not out[-1].startswith(bad):
        raise ValueError(f"GitHub's list doesn't end at {bad}; is it after {good} on the same line?")
    return [full_good, *out]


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
    p.add_argument("--ab", metavar="A,B", help="vLLM versions A,B taking turns on one card, e.g. 0.35.0,0.35.0; "
                   "an arm may carry flags: '0.14.0,0.14.0 --no-async-scheduling'")
    p.add_argument("--sweep", metavar="V1,V2,...", help="several vLLM versions taking turns on one card")
    p.add_argument("--bisect", metavar="GOOD,BAD", help="vLLM commits: find the one between them where "
                   "--metric changed, judged at one --load (D67 to D72)")
    p.add_argument("--metric", default="tpot_mean_ms")
    p.add_argument("--end-runs", type=int, default=3)
    a = p.parse_args(argv)
    if a.bisect:
        good, bad = a.bisect.split(",")
        commits = _commits_between(good, bad)
        call = modal.Function.from_name("perfhound-gpu-bench", "bisect_vllm").spawn(
            a.experiment, commits, a.requests, not a.no_soak, float(a.load), a.metric, a.end_runs)
        print(f"started bisect {a.experiment}: {len(commits) - 2} commits between {good[:9]} and {bad[:9]}, "
              f"judged by {a.metric} at {a.load} users: call {call.object_id}")
        print("Safe to close the laptop. The answer appears in perfhound-results/"
              f"{a.experiment}-bisect.json when it ends.")
        return
    if a.sweep:
        versions = a.sweep.split(",")
        call = modal.Function.from_name("perfhound-gpu-bench", "sweep").spawn(
            a.experiment, versions, a.repeats, a.requests, a.load, not a.no_soak)
        print(f"started sweep {a.experiment} ({', '.join(versions)}; {a.repeats} passes): call {call.object_id}")
        print("Safe to close the laptop. Results appear in volume perfhound-results as each run ends.")
        return
    if a.ab:
        version_a, version_b = a.ab.split(",")
        call = modal.Function.from_name("perfhound-gpu-bench", "ab").spawn(
            a.experiment, version_a, version_b, a.repeats, a.requests, a.load, not a.no_soak)
        print(f"started A/B {a.experiment} ({version_a} vs {version_b}): call {call.object_id}")
        print("Safe to close the laptop. Results appear in volume perfhound-results as each run ends.")
        return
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
