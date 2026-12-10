"""Deterministic prompts that cannot hit a prefix cache.

Inference servers cache the KV state of prompt prefixes they have seen (llama.cpp's
--cache-prompt and vLLM's automatic prefix caching are both on by default). If we sent
the same prompt twice, the second request would skip most of its prefill and look
unrealistically fast.

So every prompt starts with a unique nonce. Caches match from the first token, and the
nonce makes prompts differ at the very start, so nothing useful is reused. The body
text after the nonce is the same for a given seed, which keeps prompt length and
content identical across repeats: only the nonce changes.
"""

from __future__ import annotations

import random

_VOCAB = (
    "the of and to in is was for on that with as by at from it his an were are which this "
    "be or have had one their not but all new more has after who they been two its first "
    "time city over also would during year school can people world system river north "
    "south light water history music station game island party power village built line "
    "small place park road group early team film house second local war season field "
    "began best major main service three large public union design several long left "
    "north island machine signal memory engine render frame pixel shader driver kernel"
).split()


def make_prompts(n: int, input_words: int, seed: int, nonce_seed: int) -> list[str]:
    """n prompts of roughly input_words words each.

    seed controls the body text (identical across repeats); nonce_seed controls the
    unique prefixes (pass a fresh value per run so nothing is reused across runs).
    """
    body_rng = random.Random(seed)
    nonce_rng = random.Random(nonce_seed)
    prompts = []
    for _ in range(n):
        nonce = f"{nonce_rng.getrandbits(64):016x}"
        body = " ".join(body_rng.choice(_VOCAB) for _ in range(input_words))
        prompts.append(f"[{nonce}] Continue the following text.\n\n{body}")
    return prompts
