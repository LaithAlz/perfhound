"""What machine did this run on, and what state was it in?

Two different things, stored separately:
  machine_info()  stable identity (hardware, OS). Changes only when the machine changes.
                  Hashed into machines.fingerprint so runs on "the same machine" group together.
  volatile_env()  state observed right before each run (power source, low power mode,
                  thermal notes, load average, harness version). Never part of the identity,
                  but stored with every run so noisy runs can be explained later.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _sysctl(name: str) -> str | None:
    return _run(["sysctl", "-n", name])


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _nvidia_static() -> list[dict] | None:
    # uuid identifies the physical card. On Modal each run may land on a different GPU,
    # so two A10s are two different machines, and noise between them can be measured.
    # max_clock_mhz: two kinds of A10 host seen so far report 1695 and 1710.
    out = _run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,clocks.max.sm",
                "--format=csv,noheader,nounits"])
    if not out:
        return None
    gpus = []
    for line in out.splitlines():
        name, gpu_uuid, driver, mem, max_clock = (part.strip() for part in line.split(","))
        gpus.append({"name": name, "uuid": gpu_uuid, "driver": driver, "memory_total_mib": mem,
                     "max_clock_mhz": max_clock})
    return gpus


def machine_info() -> dict:
    info: dict = {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "logical_cpus": os.cpu_count(),
    }
    if info["os"] == "Darwin":
        info.update(
            macos=platform.mac_ver()[0],
            model=_sysctl("hw.model"),
            cpu=_sysctl("machdep.cpu.brand_string"),
            # Apple silicon has fast (performance) and slow (efficiency) cores.
            perf_cores=_int(_sysctl("hw.perflevel0.physicalcpu")),
            efficiency_cores=_int(_sysctl("hw.perflevel1.physicalcpu")),
            mem_bytes=_int(_sysctl("hw.memsize")),
        )
    elif info["os"] == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            # On Modal the sandbox (gVisor) hides the CPU's model name ("unknown"), but
            # the maker, speed and feature list still show, so record those too.
            fields: dict[str, str] = {}
            for line in cpuinfo.read_text().splitlines():
                key, _, value = line.partition(":")
                fields.setdefault(key.strip(), value.strip())
            info["cpu"] = fields.get("model name")
            info["cpu_vendor"] = fields.get("vendor_id")
            mhz = fields.get("cpu MHz")
            info["cpu_mhz"] = round(float(mhz)) if mhz else None
            flags = fields.get("flags")
            info["cpu_flags_hash"] = hashlib.sha256(flags.encode()).hexdigest()[:8] if flags else None
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            kb = _int(meminfo.read_text().splitlines()[0].split()[1])  # "MemTotal: N kB"
            info["mem_bytes"] = kb * 1024 if kb else None
    # Which cloud and region Modal placed us in (Modal runs on several clouds).
    for key, env in (("cloud", "MODAL_CLOUD_PROVIDER"), ("region", "MODAL_REGION")):
        if os.environ.get(env):
            info[key] = os.environ[env]
    gpus = _nvidia_static()
    if gpus:
        info["gpus"] = gpus
    if info["os"] == "Linux":
        info["host_type"] = host_type(info)
    return info


def host_type(info: dict) -> str:
    """A short label for the KIND of host: runs with the same label are comparable.

    Same GPU model on a different kind of host can differ by several percent: on
    Modal, A10 hosts with 970 GB of memory ran about 3.5% faster than hosts with
    176 to 357 GB. Built only from things that describe the kind of machine, not
    this particular one: memory size varies within one kind (176, 180 and 357 GB
    all ran at the same speed), and the GPU uuid names one physical card.
    """
    gpus = info.get("gpus") or [{}]
    kind = {
        "cloud": info.get("cloud"),
        "region": info.get("region"),
        "cpu_vendor": info.get("cpu_vendor"),
        # Rounded to 100 MHz: the sandbox reports e.g. 3299 on one host and 3300 on an
        # identical one (aa-a10-llama-v1), which must not count as a different kind.
        "cpu_mhz": round(info["cpu_mhz"], -2) if info.get("cpu_mhz") else None,
        "cpu_flags_hash": info.get("cpu_flags_hash"),
        "logical_cpus": info.get("logical_cpus"),
        "gpu": gpus[0].get("name"),
        "gpu_max_clock_mhz": gpus[0].get("max_clock_mhz"),
    }
    return hashlib.sha256(json.dumps(kind, sort_keys=True).encode()).hexdigest()[:10]


def _harness_version() -> dict:
    # On Modal there is no git checkout, so the launcher passes the version in.
    if os.environ.get("PERFHOUND_GIT_SHA"):
        return {"git_sha": os.environ["PERFHOUND_GIT_SHA"],
                "dirty": os.environ.get("PERFHOUND_GIT_DIRTY") == "1"}
    repo = Path(__file__).resolve().parents[2]
    sha = _run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"])
    dirty = _run(["git", "-C", str(repo), "status", "--porcelain"])
    return {"git_sha": sha, "dirty": bool(dirty)}


def volatile_env() -> dict:
    env: dict = {
        "load_avg": list(os.getloadavg()),
        "python": platform.python_version(),
        "harness": _harness_version(),
    }
    if platform.system() == "Darwin":
        batt = _run(["pmset", "-g", "batt"])
        if batt:
            env["power_source"] = batt.splitlines()[0].replace("Now drawing from", "").strip(" '")
        settings = _run(["pmset", "-g"])
        if settings:
            for line in settings.splitlines():
                parts = line.split()
                if parts and parts[0] == "lowpowermode":
                    env["low_power_mode"] = parts[1] == "1"
        therm = _run(["pmset", "-g", "therm"])
        if therm:
            env["thermal"] = [line.strip() for line in therm.splitlines() if line.strip()]
    gpu_state = _run(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu",
            "--format=csv,noheader",
        ]
    )
    if gpu_state:
        env["gpu_state"] = gpu_state.splitlines()
    return env
