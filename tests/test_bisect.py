"""The search part of the bisect, checked with fake labels whose answer we know."""

import math

import pytest

from perfhound.bisect import (
    NEW,
    OLD,
    SKIP,
    UNCLEAR,
    bisect,
    check_ends,
    classify,
    label_until_clear,
    narrowing,
    wheel_url,
)


def fake_label(commits, culprit, untestable=()):
    """Old-style before the culprit, new-style from it on; some commits can't be tested."""
    position = {c: i for i, c in enumerate(commits)}

    def label(commit):
        if commit in untestable:
            return SKIP
        return NEW if position[commit] >= position[culprit] else OLD

    return label


def test_the_hand_worked_example():
    commits = [f"c{i}" for i in range(1, 9)]  # c1 old, c8 new, the change is c4
    result = bisect(commits, fake_label(commits, "c4"))
    assert result.found == "c4"
    assert result.tested == [("c5", NEW), ("c3", OLD), ("c4", NEW)]


def test_finds_every_possible_culprit_in_666_commits_within_10_tests():
    commits = [f"c{i}" for i in range(667)]  # c0 is the good end, c666 the bad end
    worst = 0
    for culprit in commits[1:]:
        result = bisect(commits, fake_label(commits, culprit))
        assert result.found == culprit
        worst = max(worst, len(result.tested))
    assert worst <= math.ceil(math.log2(666))  # 10


def test_never_labels_the_two_ends():
    commits = [f"c{i}" for i in range(20)]
    asked = []
    label = fake_label(commits, "c7")
    bisect(commits, lambda c: asked.append(c) or label(c))
    assert "c0" not in asked and "c19" not in asked


def test_an_untestable_middle_is_replaced_by_its_neighbour():
    commits = [f"c{i}" for i in range(1, 9)]
    result = bisect(commits, fake_label(commits, "c4", untestable={"c5"}))
    assert result.found == "c4"
    assert result.tested[0] == ("c5", SKIP)
    assert result.tested[1][0] in ("c4", "c6")  # a next-door commit, not a random one


def test_an_untestable_commit_right_before_the_culprit_is_reported_honestly():
    # c4 can't be tested, so we can't know if the change is in c4 or c5: say both.
    commits = [f"c{i}" for i in range(10)]
    result = bisect(commits, fake_label(commits, "c5", untestable={"c4"}))
    assert result.found is None
    assert result.culprits == ["c4", "c5"]


def test_the_real_window_lands_on_the_async_scheduling_commit():
    # The real shape (D67, D68): good end + 666 commits, the known answer is number 295,
    # and two commits (a docs change and a CPU benchmark) have no prebuilt package.
    commits = ["good-end"] + [f"c{i}" for i in range(1, 667)]
    result = bisect(commits, fake_label(commits, "c295", untestable={"c100", "c500"}))
    assert result.found == "c295"
    assert len(result.tested) <= 11


def test_rejects_a_bad_label_and_a_list_too_short():
    with pytest.raises(ValueError):
        bisect(["c0", "c1", "c2"], lambda c: "fast")
    with pytest.raises(ValueError):
        bisect(["c0"], lambda c: OLD)


# ------------------------------------------------------------------ the labeller

OLD_END = [34.97, 34.95, 34.99]  # time per token, ms, on one card (zoom sweep, 0.13.0)
NEW_END = [34.29, 34.31, 34.27]  # 0.14.0; the halfway line is 34.63


def feed(values):
    it = iter(values)
    return lambda: next(it)


def test_a_commit_like_the_new_end_is_new_after_3_runs():
    result = label_until_clear(feed([34.30, 34.28, 34.31]), OLD_END, NEW_END, log=lambda m: None)
    assert result.label == "new" and len(result.runs) == 3
    assert result.line == pytest.approx(34.63)


def test_a_commit_like_the_old_end_is_old():
    assert classify([34.96, 34.98, 34.97], OLD_END, NEW_END).label == "old"


def test_a_close_call_gets_more_runs_before_a_label():
    # Near the line and noisy at first: unclear at 3 runs, settled by 6.
    values = [34.30, 34.60, 34.25, 34.30, 34.31, 34.29]
    result = label_until_clear(feed(values), OLD_END, NEW_END, log=lambda m: None)
    assert classify(values[:3], OLD_END, NEW_END).label == UNCLEAR
    assert result.label == "new" and len(result.runs) == 6


def test_a_commit_right_on_the_line_is_unclear_after_12_runs_not_guessed():
    values = [34.63 + d for d in (0.05, -0.05) * 6]
    result = label_until_clear(feed(values), OLD_END, NEW_END, log=lambda m: None)
    assert result.label == UNCLEAR and len(result.runs) == 12


def test_works_when_the_new_end_is_the_higher_number():
    # First token at 4 users went UP at 0.14.0: old 236 ms, new 261 ms.
    old_end, new_end = [236.0, 234.0, 238.0], [261.0, 259.0, 263.0]
    assert classify([260.0, 262.0, 258.0], old_end, new_end).label == "new"
    assert classify([235.0, 237.0, 236.0], old_end, new_end).label == "old"


def test_refuses_ends_that_are_not_clearly_different():
    with pytest.raises(ValueError, match="not clearly different"):
        check_ends([34.9, 35.0, 34.8], [34.95, 34.85, 35.0])
    check_ends(OLD_END, NEW_END)  # the real ends are fine


@pytest.mark.parametrize("wobble, max_unclear", [(0.015, 0.05), (0.04, 0.40)])
def test_wrong_labels_are_rare_even_on_a_noisy_measure(wobble, max_unclear):
    # Measured, not assumed (like adaptive.simulate). First token at 4 users moved about
    # 11%; across our sweeps its run-to-run wobble was 1.4% typically, up to 7.9% at worst.
    # A commit truly like one end must almost never get the other end's label. "Unclear"
    # is allowed: it costs runs, not truth. At 4% wobble, ends of 6 runs leave the line
    # itself uncertain, so many commits come out unclear: noisy measures need longer ends.
    import numpy as np

    rng = np.random.default_rng(0)
    old_mean, new_mean = 268.0, 238.0
    sd = old_mean * wobble
    trials, wrong, unclear = 2000, 0, 0
    for _ in range(trials):
        old_end = list(rng.normal(old_mean, sd, 6))
        new_end = list(rng.normal(new_mean, sd, 6))
        truth = rng.choice(["old", "new"])
        mean = old_mean if truth == "old" else new_mean
        result = label_until_clear(lambda mean=mean: rng.normal(mean, sd), old_end, new_end, log=lambda m: None)
        wrong += result.label not in (truth, UNCLEAR)
        unclear += result.label == UNCLEAR
    assert wrong / trials < 0.01
    assert unclear / trials < max_unclear


# ------------------------------------------------------------- per-commit packages

SHA = "11b6af5280d6d6dfb8953af16e67b25f819b3be9"
PAGE = f"""<html><body>
<a href="../../{SHA}/vllm-0.14.0rc1-cp38-abi3-manylinux_2_31_aarch64.whl">a</a><br/>
<a href="../../{SHA}/vllm-0.14.0rc1-cp38-abi3-manylinux_2_31_x86_64.whl">b</a><br/>
<a href="../../{SHA}/vllm-0.14.0rc1.dev539%2Bg11b6af528-cp38-abi3-manylinux_2_31_x86_64.whl">c</a><br/>
</body></html>"""


def test_picks_one_linux_x86_package_when_a_commit_lists_two():
    assert wheel_url(PAGE, SHA) == f"https://wheels.vllm.ai/{SHA}/vllm-0.14.0rc1-cp38-abi3-manylinux_2_31_x86_64.whl"


def test_no_package_means_none():
    assert wheel_url("<html><body></body></html>", SHA) is None
    assert wheel_url(PAGE, "0" * 40) is None  # a page for a different commit doesn't count


def test_narrowing_replays_the_window_and_ends_on_the_culprit():
    # 9 commits, culprit at position 6 (D98): the window of suspects halves at each test.
    commits = [f"c{i}" for i in range(9)]
    result = bisect(commits, fake_label(commits, "c6"))
    steps = narrowing(commits, result.tested)
    assert [(s["position"], s["label"], s["left"], s["right"]) for s in steps] == \
        [(4, OLD, 4, 8), (6, NEW, 4, 6), (5, OLD, 5, 6)]
    assert [s["suspects"] for s in steps] == [4, 2, 1]
    assert commits[steps[-1]["right"]] == result.found == "c6"


def test_a_skip_leaves_the_window_alone():
    commits = [f"c{i}" for i in range(9)]
    (step,) = narrowing(commits, [("c4", SKIP)])
    assert (step["left"], step["right"], step["suspects"]) == (0, 8, 8)
