"""The search part of the bisect, checked with fake labels whose answer we know."""

import math

import pytest

from perfhound.bisect import NEW, OLD, SKIP, bisect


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
