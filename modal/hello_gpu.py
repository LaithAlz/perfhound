"""Week 2, step 1: prove we can get a GPU on Modal and read what perfhound will record.

Run:  MODAL_PROFILE=<workspace> uv run --with modal modal run modal/hello_gpu.py
Cost: about a minute of an A10 ($0.99/hour), then the container shuts itself off.
"""

import modal

app = modal.App("perfhound-hello-gpu")

# What to read from the GPU. These become part of every run's record later:
# serial tells machines apart (Modal may hand us a different GPU each time),
# temperature and clocks are how we'll judge warm-up on the GPU (decision D51).
FIELDS = "name,serial,uuid,driver_version,temperature.gpu,clocks.sm,clocks.max.sm,power.draw,memory.total"


@app.function(gpu="A10", timeout=120)
def gpu_info() -> str:
    import subprocess

    query = subprocess.run(
        ["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv"],
        capture_output=True, text=True, check=True,
    ).stdout
    header = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout.splitlines()[2]
    return query + "\n" + header  # the header line shows the CUDA version


@app.local_entrypoint()
def main():
    print(gpu_info.remote())
