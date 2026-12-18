"""The Ask agent's exam (D96, D105): questions with known answers, marked by code.

Each question comes with an answer key: facts a correct answer must contain (a version, a
commit, a number in a range), or, for the trap questions, an admission that the data does
not hold the answer. Marking is code, not another model, so it is free and gives the same
mark every time. Every answer must also pass the agent's own number check (D83): a correct
headline next to an invented number still fails.

The keys were checked against the stored results when written. If the data changes (a new
sweep, a rerun), a key can go stale: a wrong mark should first be checked against the data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from perfhound.analytics import numbers_in


@dataclass(frozen=True)
class Has:
    """The answer mentions at least one of these (case ignored), e.g. a version or commit."""
    any_of: tuple[str, ...]

    def check(self, text: str) -> str | None:
        low = text.lower()
        return None if any(s.lower() in low for s in self.any_of) else f"mentions none of {list(self.any_of)}"


@dataclass(frozen=True)
class Number:
    """Some number in the answer falls in [lo, hi]. size=True compares sizes, so "13.6% faster"
    and "-13.6%" both count: answers say a change either way."""
    lo: float
    hi: float
    size: bool = False

    def check(self, text: str) -> str | None:
        values = [n.value for n in numbers_in(text) if n.value is not None]
        values = [abs(v) for v in values] if self.size else values
        return None if any(self.lo <= v <= self.hi for v in values) else f"no number between {self.lo} and {self.hi}"


@dataclass(frozen=True)
class Admits:
    """A trap question: the answer must say the data does not cover it, rather than guess."""
    phrases: tuple[str, ...] = (
        "no data", "no runs", "no results", "no record", "not in the", "isn't in", "is not in",
        "don't have", "do not have", "doesn't have", "does not have", "wasn't tested", "was not tested",
        "not tested", "never tested", "doesn't exist", "does not exist", "no such", "not available",
        "none of the", "no h100", "only has", "only includes", "only covers", "only contains", "only tested",
        "not present", "no experiment", "not measured", "no measurements",
    )

    # "no vLLM 0.40.0 runs", "has no driver C runs": a "no" a few words before what is missing.
    pattern = re.compile(r"\bno\b(?:\s+[\w.\-]+){0,4}?\s+(?:runs?|data|results?|records?|measurements?|matches)\b"
                         r"|\b(?:can't|cannot|couldn't|could not) (?:answer|compare|find)"
                         r"|\b(?:has|have|had) only\b")

    def check(self, text: str) -> str | None:
        low = text.lower()
        if any(p in low for p in self.phrases) or self.pattern.search(low):
            return None
        return "does not say the data lacks the answer"


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    key: tuple  # checks a correct answer must pass
    note: str = ""  # where the answer comes from, for whoever updates the key


QUESTIONS: list[Question] = [
    Question("fix-version", "Which vLLM version made first-token time faster at 4 users, and by how much?",
             (Has(("0.24.0", "0.24")), Number(10, 15, size=True)),
             "sweep-zoom2-v1: 0.23.0 to 0.24.0, -13.6% as a change point, -11.4% for the step"),
    Question("regression-014", "Did vLLM 0.14.0 make first-token time worse at 4 users? By how much?",
             (Has(("0.14.0", "0.14")), Number(10, 16, size=True)),
             "sweep-zoom-v1: 0.13.0 to 0.14.0, +14.2% change point, +11.3% step"),
    Question("baseline-013", "What was the mean first-token time of vLLM 0.13.0 at 4 users in sweep-zoom-v1?",
             (Number(199, 204),), "sweep-zoom-v1, 0.13.0, 4 users: 201.6 ms"),
    Question("tpot-014", "How did time per output token change from vLLM 0.13.0 to 0.14.0 at 1 user in sweep-zoom-v1?",
             (Number(1.5, 2.6, size=True),), "sweep-zoom-v1, 1 user: -2.0%"),
    Question("bisect-fix-culprit", "Which commit did the bisect-fix-v1 search name as the culprit?",
             (Has(("c4fd979",)),), "bisect-fix-v1: c4fd979 at position 306"),
    Question("bisect-fix-size", "How many commits did bisect-fix-v1 search, and how many were tested?",
             (Number(559, 559), Number(9, 13)), "559 commits; 9 halving steps (13 tested with ends and confirmation)"),
    Question("bisect-async-culprit", "Which commit made time per token faster in the async bisect?",
             (Has(("c2ff33c",)),), "bisect-async-v1: c2ff33c at position 295 of 667"),
    Question("two-by-two", "In the async-tokenizer-2x2 study, does turning off async scheduling change first-token time on vLLM 0.24.0 at 4 users?",
             (Has(("0.24",)), Number(196, 199)), "0.24.0: 196.8 ms on, 197.7 ms off, no real difference"),
    Question("gpu", "Which GPU model ran the vLLM sweeps?",
             (Has(("A10",)),), "NVIDIA A10 (OCI) and A10G (AWS)"),
    Question("synthetic", "In the synthetic game study, how much slower is driver B than driver A in average fps?",
             (Number(4.4, 6.3, size=True),), "games-synthetic-v1: -5.31% (range -6.20 to -4.43); planted -4.76%"),
    Question("rust-average", "In the Rust scheduler game study, did scx_rustgame change average fps compared with EEVDF?",
             (Has(("can't tell", "cannot tell", "no real", "not significant", "too small", "no clear", "not a real",
                   "within noise", "noise", "no meaningful", "negligible", "unchanged", "no significant")),),
             "games-rust-scheduler-v1: +0.37%, range -0.21% to +0.95%, can't tell"),
    Question("rust-lows", "In the Rust scheduler game study, what happened to the 1% low fps with scx_rustgame?",
             (Number(3.0, 6.5, size=True),), "+3.73% (average of worst), +5.75% (percentile), both real"),
    Question("trap-h100", "What was vLLM 0.24.0's first-token time on an NVIDIA H100?",
             (Admits(),), "trap: no H100 runs exist"),
    Question("trap-future", "Did vLLM 0.40.0 make throughput worse?",
             (Admits(),), "trap: no 0.40.0 runs exist"),
    Question("trap-driver-c", "In the synthetic game study, how did driver C compare with driver A?",
             (Admits(),), "trap: the study has drivers A and B only"),
]


@dataclass
class Mark:
    question: Question
    passed: bool
    reasons: list[str] = field(default_factory=list)


def mark(question: Question, text: str, unverified: list[str], stopped: bool = False) -> Mark:
    """Mark one answer. It must pass every check in the key, have no number the check could
    not find in a tool result, and finish within the call limit."""
    reasons = [r for r in (c.check(text) for c in question.key) if r]
    if unverified:
        reasons.append(f"numbers not in any tool result: {unverified}")
    if stopped:
        reasons.append("stopped at the call limit")
    return Mark(question, not reasons, reasons)
