"""Read what a vLLM server printed while starting up (D61).

At startup vLLM prints how long each step took and the value of every setting,
including the ones it picked itself. parse_startup() pulls out the numbers worth
comparing between versions (they become metrics of a "startup" run) and a few facts
about how the server chose to run (they go into the run's env).

Log wording changes between vLLM versions, so every pattern is optional: a line that
isn't found is simply left out, never guessed.
"""

from __future__ import annotations

import re

# (metric name, pattern, which group holds the number)
_METRICS = [
    ("load_weights_s", r"Loading weights took ([\d.]+) seconds", 1),
    # 0.27.0 leaves out the word "memory": "Model loading took 15.0 GiB and 6.3 seconds".
    ("model_memory_gib", r"Model loading took ([\d.]+) GiB", 1),
    ("model_load_s", r"Model loading took [\d.]+ GiB (?:memory )?and ([\d.]+) seconds", 1),
    ("graph_capture_s", r"Graph capturing finished in ([\d.]+) secs", 1),
    ("init_engine_s", r"init engine .*?took ([\d.]+) s", 1),
    ("compile_s", r"init engine .*?\(compilation: ([\d.]+) s\)", 1),
    ("kv_cache_gib", r"Available KV cache memory: ([\d.]+) GiB", 1),
    ("kv_cache_tokens", r"GPU KV cache size: ([\d,]+) tokens", 1),
]


def parse_startup(text: str) -> dict:
    """{"metrics": {name: number}, "facts": {name: text}} from a vLLM startup log."""
    metrics: dict[str, float] = {}
    for name, pattern, group in _METRICS:
        m = re.search(pattern, text)
        if m:
            metrics[name] = float(m.group(group).replace(",", ""))
    facts: dict[str, str] = {}
    if m := re.search(r"Initializing a V1 LLM engine \(v([^)]+)\)", text):
        facts["engine_version"] = m.group(1)
    if "Using Transformers modeling backend" in text:
        facts["model_code"] = "transformers"  # Hugging Face's model code, run inside vLLM
    elif "Resolved architecture" in text:
        facts["model_code"] = "vllm"  # vLLM's own implementation of the model
    if m := re.search(r"Using (\w+) attention backend", text) or re.search(r"attention\s*\|\s*\d+\s*\|\s*(\w+)", text):
        facts["attention_backend"] = m.group(1)
    return {"metrics": metrics, "facts": facts}
